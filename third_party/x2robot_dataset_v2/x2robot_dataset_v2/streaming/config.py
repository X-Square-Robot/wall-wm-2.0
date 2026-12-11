"""The streaming assembly line.

The entry point is the dataset_type dispatch in ``X2RobotDataset.from_config``
— this module owns every orange station of figure 3:

    streaming section -> StreamingSpec (task semantics check: frames XOR ratio)
    path lists -> Manifest (global dedup)
    rank0: backend + probe (FilterChain injection + process pool) +
           resume-or-fresh + IngestPipeline + SnapshotManager +
           SchedulerService (embedded thread)
    other ranks: only compute the scheduler URL (MASTER_ADDR:MASTER_PORT+1,
           convention = discovery)
    all ranks: LeaseClient parameters + X2RobotStreamingDataset (shared
           components injected)

Returns ``(dataset, None)``: no sampler — "which frame, how to batch" is
handed to the scheduler entirely; the trainer side wires
``DataLoader(ds.start(), batch_size=None)``.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import errno
import json
import logging
import os
import socket
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from x2robot_dataset_v2.common.yaml_env import (
    load_dataset_yaml,
    resolve_dataset_path,
    resolve_include_path,
)
from x2robot_utils.constants.registry import default_dataset_type
from x2robot_dataset_v2.streaming.manifest import Manifest

__all__ = ["StreamingSpec", "parse_streaming_spec", "build_manifest",
           "bootstrap_scheduler", "build_streaming_from_cfg"]

logger = logging.getLogger(__name__)

_DEF_MASTER_PORT = 8787   # stands in for MASTER_PORT outside torchrun;
                          # scheduler port = MASTER_PORT+1 -> default 8788


@dataclass(frozen=True)
class StreamingSpec:
    """Parsed streaming config section (all validated)."""

    task_names: List[str]
    task_ratios: List[float]                  # normalised; derived from frames when given
    task_paths: List[List[str]]
    frames_budget: Optional[Dict[str, int]]   # F_i anchor budgets (ΣF = epoch axis)
    budget_unit: Optional[str]                # frames | events: must match the anchor
                                              # mode's unit (mixing events and
                                              # frames slows τ(t) by 1-2 orders)
    buffer_backend: str                       # posix | direct | juicefs
    buffer_bytes: int
    est_ep_bytes: int
    backend_params: Dict[str, Any]            # posix: src_root/buffer_dir;
                                              # juicefs: SDK client params + prefixes
    cam_mapping: Dict[str, str]
    episode_type: str
    scheduler: Dict[str, Any]                 # snapshot_dir/interval/ttl/port…
    client: Dict[str, Any]                    # prefetch_anchors etc., passed through
    batch_size: int
    balance: Optional[Dict[str, Any]] = None  # cosine_warmup τ(t):
                                              # {tau_start/tau_end/
                                              #  warmup_epochs/inventory}
    sources_cfg: Optional[Dict[str, Any]] = None  # sources read-through:
                                              # {topics_by_task, path_map,
                                              #  train_test_split, val_list_out}
    task_attrs: Optional[Dict[str, dict]] = None  # 任务名 → 该任务首个 topic 的
                                              # {hq_caption, episode_type,
                                              #  cam_mapping}:监控面板 / 无
                                              # sources 直读时的兜底
    topic_cfgs: Optional[Dict[str, dict]] = None  # topic 目录 → 该 topic 的
                                              # 完整 paths[] 条目(已按
                                              # samplers.data_source 的继承
                                              # 规则合并 dataset / source 级
                                              # 属性):live probe 据此构造
                                              # Episode,与 indexed 同源


def _read_paths(entry: Any, config_dir: str) -> List[str]:
    """The paths field: an inline list, or a txt manifest (one path per line, # comments)."""
    if isinstance(entry, (list, tuple)):
        return [str(p) for p in entry]
    path = resolve_dataset_path(entry, config_dir)
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(line)
    if not out:
        raise ValueError(f"empty path list file: {path}")
    return out


def parse_streaming_spec(cfg: Dict[str, Any], config_dir: str
                         ) -> StreamingSpec:
    s = cfg.get("streaming")
    if not isinstance(s, dict):
        raise ValueError("dataset_type: streaming needs a dataset.streaming section "
                         "(tasks/buffer/scheduler)")
    tasks_cfg = s.get("tasks")
    if not tasks_cfg and not s.get("sources_include"):
        raise ValueError("streaming.tasks must not be empty (or use "
                         "streaming.sources_include to read the original sources list)")

    # ---- sources read-through: the original 2608 sources yml
    # (topic-level list, each with task_name/hq_caption/episode_type) ->
    # grouped by task.  Episode expansion (listdir) happens in rank0's
    # bootstrap; here only light parsing, run on every rank (clients need
    # task names and ratios).  ratio uses "topic count" as a proxy — the
    # scheduler's target (episode counts after rank0's expansion, or τ(t)
    # with balance on) replaces it.
    sources_cfg = None
    task_attrs: Dict[str, dict] = {}
    topic_cfgs: Dict[str, dict] = {}
    _inconsistent_tasks: set = set()
    # topics that name no episode_type of their own take the registry default
    # (the streaming-level episode_type when no registry is configured)
    topic_default_type = default_dataset_type() or s.get("episode_type")
    if s.get("sources_include"):
        from x2robot_dataset_v2.samplers.data_source import (
            _is_episode_list_entry, _load_episode_entries_from_file,
            source_defaults, topic_configs)

        # 一个文件或一组文件(与 indexed 的 dataset.sources_include 同形)
        inc = resolve_include_path(s["sources_include"], config_dir)
        inc_list = [inc] if isinstance(inc, (str, os.PathLike)) else list(inc)
        entries = []
        # 逐 episode 列表的 source(paths 里的 episodes / episodes_file 条目,
        # indexed 的 DataSource.from_config 同一格式):每条 episode 继承
        # source 级默认值 + 条目级键,再叠自己的字典;这里直接得到 episode
        # 路径,rank0 展开时不 readdir。用途:事件配方 —— 只有 QC 过的
        # episode 才有 caption,按 topic 枚举再逐条筛会把 99% 的 probe 花在
        # 拒绝上。
        listed: List[dict] = []
        for inc_path in inc_list:
            doc = load_dataset_yaml(inc_path)
            # 每条 topic 经 samplers.data_source.topic_configs 合并 dataset /
            # source 级属性 —— 与 indexed 的 DataSource.from_config 同一条
            # 规则,所以同一份列表在两条路径上意思相同。
            for src in (doc or {}).get("sources", []):
                # processors: {name: null} disables that processor for the source's
                # episodes (e.g. action on video-only data); a per-source
                # replacement is not supported on the streaming path
                procs = src.get("processors") or {}
                disabled = tuple(sorted(k for k, v in procs.items() if v is None))
                overridden = sorted(k for k, v in procs.items() if v is not None)
                if overridden:
                    logger.warning(
                        "source %r: per-source processors override %s is not supported "
                        "on the streaming path (only null disables); using the "
                        "global processors", src.get("name"), overridden)
                extra = {"processors_disabled": disabled} if disabled else {}
                entries.extend({**e, **extra} for e in topic_configs(src, cfg))
                defaults = {**source_defaults(src, cfg), **extra}
                for entry in src.get("paths", []) or []:
                    if not _is_episode_list_entry(entry):
                        continue
                    entry_defaults = {
                        **defaults,
                        **{k: v for k, v in entry.items()
                           if k not in ("episodes", "episodes_file")},
                    }
                    raw = (list(entry["episodes"]) if "episodes" in entry
                           else _load_episode_entries_from_file(str(entry["episodes_file"])))
                    for ep in raw:
                        if isinstance(ep, str):
                            ep = {"path": ep}
                        elif not isinstance(ep, dict) or "path" not in ep:
                            raise ValueError(
                                f"{inc_path}: episode entry must be a path or a dict "
                                f"with 'path', got {ep!r}")
                        listed.append({**entry_defaults, **ep})
        if not entries and not listed:
            raise ValueError(f"sources_include 没有 topic / episode 条目: {inc_list}")
        pmap = dict(s.get("sources_path_map") or {})

        def _mapped(p: str) -> str:
            for old, new in pmap.items():
                if p.startswith(old):
                    return new + p[len(old):]
            return p

        def _video_root(e: dict) -> Optional[str]:
            # camera mp4s kept outside the episode directory
            # (common.cam_video.resolve_cam_mp4), path-mapped like the topic
            root = str(e.get("video_root") or "").strip()
            return _mapped(root) if root else None

        def _note_task(tn: str, e: dict) -> None:
            # task summary (dashboard per episode_type; the attributes of a
            # tasks[] deployment): the first-seen topic's values; a task whose
            # topics disagree is reported once below
            cm = e.get("cam_mapping")
            row = {"hq_caption": e.get("hq_caption"),
                   "episode_type": e.get("episode_type", topic_default_type),
                   "cam_mapping": dict(cm) if isinstance(cm, dict) and cm else None,
                   "processors_disabled": tuple(e.get("processors_disabled") or ())}
            if tn not in task_attrs:
                task_attrs[tn] = row
            elif task_attrs[tn] != row:
                _inconsistent_tasks.add(tn)

        topics_by_task: Dict[str, list] = {}
        episodes_by_task: Dict[str, list] = {}
        repeated: Dict[str, int] = {}
        for e in entries:
            tp = _mapped(str(e["path"]))
            # A topic listed twice (two lists naming the same directory, e.g. a
            # takeover topic in both the main and the recovery list) is one
            # topic: the first entry owns it. The Manifest refuses duplicate
            # episode paths -- rightly, leases are per episode index.
            if tp in topic_cfgs:
                repeated[tp] = repeated.get(tp, 1) + 1
                continue
            tn = str(e.get("task_name", "vga"))
            topics_by_task.setdefault(tn, []).append(tp)
            topic_cfgs[tp] = {**e, "path": tp, "task_name": tn}
            if _video_root(e):
                topic_cfgs[tp]["video_root"] = _video_root(e)
            _note_task(tn, e)
        # 逐条列出的 episode:其 topic 目录若已被某个 topic 条目整目录拥有,
        # 这些条目会与 readdir 的结果重复 —— 跳过(topic 条目先到先得);
        # 否则登记 topic 目录的属性(probe 按 topic 目录取属性)并把路径
        # 直接交给展开阶段
        skipped_listed = 0
        listed_topics = set()
        for e in listed:
            ep_path = _mapped(str(e["path"]))
            tp = os.path.dirname(ep_path.rstrip("/"))
            tn = str(e.get("task_name", "vga"))
            if tp in topic_cfgs and tp not in listed_topics:
                skipped_listed += 1
                continue
            if tp not in topic_cfgs:
                listed_topics.add(tp)
                topic_cfgs[tp] = {**{k: v for k, v in e.items() if k != "path"},
                                  "path": tp, "task_name": tn}
                if _video_root(e):
                    topic_cfgs[tp]["video_root"] = _video_root(e)
                _note_task(tn, e)
            episodes_by_task.setdefault(tn, []).append(ep_path)
        if repeated:
            logger.warning("%d topics appear more than once across sources_include; "
                           "the first entry of each is kept, e.g. %s",
                           len(repeated), sorted(repeated)[:3])
        if _inconsistent_tasks:
            # one summary line (per topic x every rank would flood the log);
            # mixed episode_type within a task spanning collection plans is
            # normal. The scheduler keeps the first-seen task row, the probe
            # reads each topic's own entry.
            logger.warning("%d task(s) have inconsistent topic attributes (hq_caption/"
                           "episode_type/cam_mapping/processors); the scheduler keeps "
                           "the first seen, the probe uses each topic's entry; e.g. %s",
                           len(_inconsistent_tasks), sorted(_inconsistent_tasks)[:5])
        if skipped_listed:
            logger.warning("%d listed episodes belong to topics a topic entry already "
                           "owns whole; the topic entry wins", skipped_listed)
        if listed:
            logger.info("sources_include: %d episodes listed one by one across %d "
                        "topics / %d tasks (no readdir for these)",
                        sum(len(v) for v in episodes_by_task.values()),
                        len(listed_topics), len(episodes_by_task))
        for tn in episodes_by_task:
            topics_by_task.setdefault(tn, [])
        sources_cfg = {
            "topics_by_task": topics_by_task,
            "episodes_by_task": episodes_by_task,
            "train_test_split": s.get("train_test_split"),
            "val_list_out": s.get("val_list_out"),
        }
        # synthesise tasks_cfg (paths are placeholders, replaced at rank0's
        # expansion).  Default ratio ∝ topic count (no epoch axis,
        # epoch_float stays None).  With streaming.inventory_file (a
        # per-task inventory .json) it becomes events = inventory = the
        # task's event stock: ΣF is the epoch-axis denominator and
        # sampler.task_balance cosine_warmup works.
        inv_file = s.get("inventory_file")
        if inv_file:
            inv_path = inv_file if os.path.isabs(inv_file) \
                else os.path.join(config_dir, inv_file)
            with open(inv_path) as f:
                inv_json = json.load(f)
            inv_tasks = inv_json.get("per_task") or inv_json
            dropped = [n for n in list(topics_by_task)
                       if n not in inv_tasks
                       or int(float(inv_tasks[n].get("events_total", 0))) <= 0]
            if dropped:
                logger.warning(
                    "streaming.inventory_file: skipping %d task(s) with missing "
                    "or zero events_total at runtime (e.g. %s); sources are "
                    "not edited, the remaining tasks still use cosine",
                    len(dropped), sorted(dropped)[:8])
                for n in dropped:
                    topics_by_task.pop(n, None)
                    task_attrs.pop(n, None)
            if not topics_by_task:
                raise ValueError(
                    f"streaming.inventory_file {inv_path}: no tasks left after "
                    f"dropping {len(dropped)} task(s) with missing or zero "
                    "events_total; cosine_warmup needs a positive inventory")
            tasks_cfg = [{"name": n,
                          "events": int(float(inv_tasks[n]["events_total"])),
                          "inventory": int(float(inv_tasks[n]["events_total"])),
                          "paths": []}
                         for n in sorted(topics_by_task)]
        else:
            # ratio 代理:topic 数,逐条列出的 episode 按其 topic 目录数计
            listed_tp: Dict[str, set] = {}
            for n, eps in (episodes_by_task or {}).items():
                listed_tp[n] = {os.path.dirname(p.rstrip("/")) for p in eps}
            tasks_cfg = [{"name": n,
                          "ratio": float(len(tps) + len(listed_tp.get(n, ()))),
                          "paths": []}
                         for n, tps in sorted(topics_by_task.items())]

    names, paths_all = [], []
    frames: Dict[str, int] = {}
    ratios_raw: Dict[str, float] = {}
    budget_unit: Optional[str] = None
    for t in tasks_cfg:
        name = str(t["name"])
        names.append(name)
        paths_all.append([] if sources_cfg is not None
                         else _read_paths(t["paths"], config_dir))
        has = [k for k in ("frames", "events", "ratio") if k in t]
        if len(has) != 1:
            raise ValueError(
                f"task {name!r}: frames/events (the F_i anchor budget; unit must "
                "match the anchor mode) and ratio are mutually exclusive")
        if has[0] == "ratio":
            ratios_raw[name] = float(t["ratio"])
        else:
            if budget_unit is not None and budget_unit != has[0]:
                raise ValueError(
                    f"streaming.tasks mixes budget units: {budget_unit} and "
                    f"{has[0]} — all tasks must share one unit")
            budget_unit = has[0]
            frames[name] = int(t[has[0]])
    if frames and ratios_raw:
        raise ValueError(
            "streaming.tasks mixes two semantics: "
            f"frames={sorted(frames)} ratio={sorted(ratios_raw)} — "
            "the algorithm side's F_i frame budgets and hand-written ratios cannot both appear")
    if frames:
        total = sum(frames.values())
        if total <= 0:
            raise ValueError("ΣF must be positive")
        ratios = [frames[n] / total for n in names]
        budget: Optional[Dict[str, int]] = dict(frames)
    else:
        vals = [ratios_raw[n] for n in names]
        ssum = sum(vals)
        if ssum <= 0 or any(v <= 0 for v in vals):
            raise ValueError("ratio must be positive")
        ratios = [v / ssum for v in vals]
        budget = None

    buf = dict(s.get("buffer") or {})
    backend = str(buf.pop("backend", "posix"))
    if backend not in ("posix", "direct", "juicefs"):
        raise ValueError(f"unknown buffer.backend: {backend!r}")
    buffer_bytes = int(float(buf.pop("size_bytes")))
    sched = dict(s.get("scheduler") or {})
    client = dict(s.get("client") or {})
    # batch_size: the indexed location (sampler section) first, client section as fallback
    batch = (cfg.get("sampler") or {}).get("batch_size") \
        or client.pop("batch_size", None)
    if not batch:
        raise ValueError("batch_size is required (sampler.batch_size or "
                         "streaming.client.batch_size)")
    globals_cfg = cfg.get("globals") or {}
    cam_mapping = dict(s.get("cam_mapping")
                       or globals_cfg.get("cam_mapping") or {})
    if not cam_mapping:
        raise ValueError("cam_mapping is required (globals.cam_mapping or "
                         "streaming.cam_mapping) — the probe needs it to build Episodes")

    # time-varying ratios: sampler.task_balance cosine_warmup -> the
    # client recomputes r_i(t) ∝ inventory_i^(1/τ(t)) from epoch_float.
    # inventory = events per task (budgeted once from the catalog,
    # cost-cache philosophy), written in streaming.tasks[].inventory.
    # Other balance types are unsupported for now (2608 configs use only
    # cosine_warmup).
    balance = None
    tb = dict((cfg.get("sampler") or {}).get("task_balance") or {})
    if tb:
        if tb.get("type") != "cosine_warmup":
            raise NotImplementedError(
                f"streaming only supports task_balance.type=cosine_warmup for now, "
                f"got {tb.get('type')!r}")
        if tb.get("unit", "events") != "events":
            raise NotImplementedError(
                "under streaming event anchors task_balance.unit only supports events"
                "(anchor = event, so the quota unit matches by construction)")
        inv = []
        for t in tasks_cfg:
            if "inventory" not in t:
                raise ValueError(
                    f"task {t['name']!r}: cosine_warmup needs a per-task "
                    "inventory (event stock, budgeted from the catalog)")
            inv.append(int(t["inventory"]))
        if not frames:
            raise ValueError(
                "cosine_warmup needs anchor-budget semantics (tasks[].frames/events, "
                "ΣF = epoch-axis denominator) — with ratio semantics epoch_float stays "
                "None and τ(t) silently never applies")
        params = dict(tb.get("params") or {})
        balance = {
            "tau_start": float(params.get("tau_start", 1.0)),
            "tau_end": float(params.get("tau_end", 5.0)),
            "warmup_epochs": float(params.get("warmup_epochs", 10)),
            "inventory": inv,
        }
    if int(buf.pop("min_episodes_per_task", 0) or 0):
        raise ValueError(
            "buffer.min_episodes_per_task belonged to the removed quota "
            "admission (due-point admission has no per-task quotas); "
            "delete the key")
    admission = (s.get("scheduler") or {}).get("admission", "due")
    if admission != "due":
        raise ValueError(
            f"scheduler.admission={admission!r} was removed: due-point "
            "admission is the only one (delete the key)")
    if "episode_type" in s:
        episode_type = s["episode_type"]
    else:
        episode_type = default_dataset_type()
        if episode_type is None:
            raise ValueError(
                "streaming.episode_type is required; set it explicitly or provide "
                "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
            )
    return StreamingSpec(
        sources_cfg=sources_cfg, task_attrs=(task_attrs or None),
        topic_cfgs=(topic_cfgs or None),
        task_names=names, task_ratios=ratios, task_paths=paths_all,
        frames_budget=budget, buffer_backend=backend,
        buffer_bytes=buffer_bytes,
        est_ep_bytes=int(float(buf.pop("est_ep_bytes", 100_000_000))),
        backend_params=buf,
        cam_mapping=cam_mapping,
        episode_type=str(episode_type),
        scheduler=sched, client=client, batch_size=int(batch),
        balance=balance, budget_unit=budget_unit)


def _expand_sources(spec: StreamingSpec) -> StreamingSpec:
    """rank0 expansion for sources read-through: topic dirs ->
    episode dirs, optional deterministic train/val split (same function and
    seed as indexed; the one difference: the lazy streaming design has no
    frame counts, so the split is by episode count with "1 per episode" —
    noted here; per-episode parity with indexed needs frame counts from the
    catalog).  The val side is written to val_list_out (for the indexed val
    config) and never enters the training manifest."""
    sc = spec.sources_cfg
    topics_by_task = sc["topics_by_task"]
    episodes_by_task = sc.get("episodes_by_task") or {}

    def _expand_topic(tp: str) -> list:
        # scandir: the directory entry already says whether a child is a
        # directory (d_type), so this is one readdir per topic instead of a
        # readdir plus one stat per episode -- on a FUSE mount roughly 2 ms
        # vs 11 ms per topic, which adds up to minutes on lists of 10^5
        # topics. More than 32 threads does not help there.
        try:
            with os.scandir(tp) as it:
                return sorted(e.path for e in it if e.is_dir(follow_symlinks=False))
        except OSError:
            return []

    t_enum = time.monotonic()
    task_paths: List[List[str]] = []
    all_pairs = []                          # (task_idx, ep_dict) for the split
    with concurrent.futures.ThreadPoolExecutor(32) as ex:  # parallel FUSE readdir IO
        for ti, name in enumerate(spec.task_names):
            eps: List[str] = []
            for lst in ex.map(_expand_topic, topics_by_task.get(name, [])):
                eps.extend(lst)
            # episodes listed one by one (episode-list sources): no readdir
            eps.extend(episodes_by_task.get(name, []))
            task_paths.append(eps)
    n_total = sum(len(x) for x in task_paths)
    if n_total == 0:
        raise ValueError("sources 展开后没有任何 episode(检查 "
                         "sources_path_map 前缀映射)")
    logger.info("sources 展开:%d tasks / %d episodes(%d topics, %.0fs)",
                len(task_paths), n_total,
                sum(len(v) for v in topics_by_task.values()),
                time.monotonic() - t_enum)

    split = sc.get("train_test_split")
    if split:
        from x2robot_dataset_v2.samplers.frame_index import (
            _deterministic_train_val_split)
        for ti in range(len(task_paths)):
            for pth in task_paths[ti]:
                all_pairs.append({"path": pth, "num_frames": 1,
                                  "_ti": ti})
        train, val = _deterministic_train_val_split(all_pairs, float(split))
        task_paths = [[] for _ in spec.task_names]
        for d in train:
            task_paths[d["_ti"]].append(d["path"])
        # no task may end up empty after the split (a one-episode task can
        # land entirely in val -> Manifest refuses -> rank0 dies, other
        # ranks idle).  The task table is part of the lease protocol every
        # rank parses on its own, so rank0 cannot drop a task unilaterally;
        # instead pull that task's first val episode back into train
        # deterministically (val one shorter, table consistent).
        first_val_of: Dict[int, dict] = {}
        for d in val:
            first_val_of.setdefault(d["_ti"], d)
        pulled_ids = set()
        for ti in range(len(task_paths)):
            if not task_paths[ti] and ti in first_val_of:
                back = first_val_of[ti]
                task_paths[ti].append(back["path"])
                pulled_ids.add(id(back))
        if pulled_ids:
            val = [d for d in val if id(d) not in pulled_ids]
            logger.warning("train/val split left %d task(s) without a train episode; "
                           "pulled 1 val episode back each to keep the table non-empty "
                           "(small tasks; val is %d shorter)",
                           len(pulled_ids), len(pulled_ids))
        if sc.get("val_list_out"):
            with open(sc["val_list_out"], "w") as f:
                f.write("\n".join(d["path"] for d in val) + "\n")
        logger.info("train/val split %.2f: train %d / val %d (val list -> %s)",
                    float(split), len(train), len(val),
                    sc.get("val_list_out") or "not written")

    # ratio mode: exact ratios from expanded episode counts (parsing used
    # topic counts as a proxy).  An events / frames budget already fixes
    # them; the scheduler ships its target to every client either way.
    if spec.frames_budget is not None:
        return dataclasses.replace(spec, task_paths=task_paths)
    counts = np.array([max(1, len(x)) for x in task_paths], dtype=np.float64)
    return dataclasses.replace(spec, task_paths=task_paths,
                               task_ratios=(counts / counts.sum()).tolist())


def task_types(spec: StreamingSpec) -> List[str]:
    """episode_type per task (first-seen topic attributes), in spec order."""
    return [(spec.task_attrs or {}).get(n, {}).get("episode_type",
                                                    spec.episode_type)
            for n in spec.task_names]


def pack_layouts(spec: StreamingSpec,
                 dataset_cfg: Optional[Dict[str, Any]]) -> Optional[List[tuple]]:
    """Per task, its pack layout_key (first-seen topic attributes) when the
    sampler packs events (vga_packing), else None."""
    cfg = dataset_cfg or {}
    if (cfg.get("sampler") or {}).get("type") != "vga_packing":
        return None
    from x2robot_dataset_v2.streaming.client import layout_key
    n_views = int((((cfg.get("processors") or {}).get("action") or {})
                   .get("params") or {}).get("action_num_views", 3))
    attrs = spec.task_attrs or {}
    return [layout_key(attrs.get(n, {}).get("cam_mapping") or spec.cam_mapping,
                       attrs.get(n, {}).get("processors_disabled") or (),
                       n_views)
            for n in spec.task_names]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        raise ValueError(f"environment {name}={raw!r} is not an integer") from None


def sync_world_size(spec: StreamingSpec) -> int:
    """Ranks that build a streaming dataset, i.e. vote in the pack class
    sync: ``scheduler.world_size`` when set (fewer than the job's processes,
    e.g. one data producer per sequence-parallel group), else the size of
    the initialized process group, else WORLD_SIZE.  A count above the real
    voters holds every round open until pack_sync_timeout_s."""
    raw = spec.scheduler.get("world_size")
    source = "scheduler.world_size"
    if raw is None:
        ws, source = None, "process group"
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                ws = dist.get_world_size()
        except Exception:
            ws = None
        if ws is None:
            ws, source = _env_int("WORLD_SIZE", 1), "WORLD_SIZE"
        raw = ws
    try:
        ws = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{source}={raw!r} is not an integer") from None
    if ws < 1:
        raise ValueError(f"{source}={ws} must be >= 1")
    logger.info("pack class sync: %d voting ranks (from %s)", ws, source)
    return ws


def descriptor_queue_depth(spec: StreamingSpec) -> int:
    """Packs (batches) each rank's feeder deals ahead: streaming.client.
    descriptor_queue_depth, else the dataset default.  One value for the
    dataset's queue and the scheduler's start gate."""
    from x2robot_dataset_v2.streaming.dataset import DESCRIPTOR_QUEUE_DEPTH
    return int(spec.client.get("descriptor_queue_depth",
                               DESCRIPTOR_QUEUE_DEPTH))


def build_manifest(spec: StreamingSpec) -> Manifest:
    return Manifest(list(zip(spec.task_names, spec.task_ratios,
                             spec.task_paths)))


def _load_expanded_manifest_cache(path, spec):
    """Load a fixed-corpus expansion without repeating listdir/hash work.

    This is strictly opt-in: the path is the dataset identity chosen by the
    caller. Run-local scheduler/client settings always come from the current
    spec, so scheduler RNG and snapshots start exactly as they do on a miss.
    """
    import pickle

    with open(path, "rb") as stream:
        payload = pickle.load(stream)
    if payload.get("version") != 1:
        raise ValueError(f"Unsupported expanded manifest cache: {path}")
    cached_spec = payload["spec"]
    spec = dataclasses.replace(
        cached_spec,
        scheduler=spec.scheduler,
        backend_params=spec.backend_params,
        client=spec.client,
        batch_size=spec.batch_size,
    )
    return spec, payload["manifest"]


def _save_expanded_manifest_cache(path, spec, manifest):
    import pickle

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as stream:
        pickle.dump(
            {"version": 1, "spec": spec, "manifest": manifest},
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(tmp, path)


def _build_backend(spec: StreamingSpec):
    p = dict(spec.backend_params)
    if spec.buffer_backend == "direct":
        from x2robot_dataset_v2.streaming.backend import DirectBackend
        return DirectBackend(str(p["src_root"]),
                             concurrency=int(p.get("concurrency", 16)))
    if spec.buffer_backend == "posix":
        from x2robot_dataset_v2.streaming.backend import PosixBackend
        return PosixBackend(str(p["src_root"]), str(p["buffer_dir"]))
    from x2robot_dataset_v2.streaming.backend import JuiceFSBackend
    if "read_via" in p:
        logger.warning("buffer.read_via is gone: data reads always go "
                       "through FUSE (key ignored)")
    client_cfg = p.get("client")
    if client_cfg:
        from juicefs import Client                  # SDK ships in the training image
        client_kw = dict(client_cfg)
        name = client_kw.pop("name")
        client = Client(name, **client_kw)
    else:
        # no explicit buffer.client -> build from JFS_* env (the token lives in env only, never config/git)
        from x2robot_dataset_v2.streaming.backend import get_client
        client = get_client()
    return JuiceFSBackend(
        client,
        control_prefix=p.get("control_prefix") or "",   # None would break rstrip
        read_prefix=p.get("read_prefix") or "",
        # a shared cache group is never evicted by default (other tenants' blocks); enable for a private group
        evict_on_drop=bool(p.get("evict_on_drop", False)),
        warmup_threads=int(p.get("warmup_threads", 8)))


def _snapshot_identity(manifest: Manifest, anchor_mode: str) -> str:
    """Snapshot-dir identity = manifest fingerprint + anchor mode.  A
    frame-anchor snapshot resumed under a pack/event config is misaligned
    throughout (_anchor_ranges in frame vs event space, meta without
    event_costs = poison leases) — a mode change needs a new or emptied dir."""
    return manifest.fingerprint() + f"|anchors={anchor_mode}"


_SNAPSHOT_MISMATCH_POLICIES = frozenset({"raise", "fresh"})


def _archive_snapshots(snap_dir: str, snaps: List[str], fp_path: str) -> str:
    """指纹不符 + snapshot_mismatch=fresh:把旧快照连同旧 manifest.fp
    挪进 ``<snap_dir>/stale-<时刻>/``(SnapshotManager 只认顶层
    ``snap-*.npz``,子目录不入列),目录留证不删。返回归档目录。"""
    stale = os.path.join(
        snap_dir, time.strftime("stale-%Y%m%d-%H%M%S", time.gmtime()))
    os.makedirs(stale, exist_ok=True)
    for path in list(snaps) + [fp_path]:
        try:
            os.replace(path, os.path.join(stale, os.path.basename(path)))
        except FileNotFoundError:
            pass
    return stale


def bootstrap_scheduler(
    spec: StreamingSpec,
    filter_chain,
    dataset_cfg: Optional[Dict[str, Any]],
    *,
    rank: int,
    master_addr: str,
    master_port: int,
    anchor_mode: str = "frame",     # event = vga semantics (anchor = event index)
    auth_token: str = "",
    training_checkpoint: str | None = None,
):
    """rank0 brings up the whole scheduler (resume-or-fresh); other ranks
    only compute the URL.

    Returns (url, service|None).  Port convention: scheduler.port unset /
    "auto" = MASTER_PORT+1 — reuses the env torchrun injects, no registry.
    The Manifest is built on rank0 only: an 80M-path manifest costs GBs of
    transient memory and tens of seconds of CPU; other ranks need only the
    task names/ratios from the spec."""
    port_cfg = spec.scheduler.get("port", "auto")
    port = (master_port + 1 if port_cfg in (None, "auto")
            else int(port_cfg))
    if rank != 0:
        if port == 0:
            raise ValueError(
                "scheduler.port=0 (ephemeral) works only in single-process / test runs — "
                "in a multi-rank deployment the other ranks cannot discover an ephemeral "
                "port; use auto (MASTER_PORT+1) or a fixed port")
        return f"http://{master_addr}:{port}", None

    from x2robot_dataset_v2.streaming.probe import (
        X2EpisodeProbe, pool_initializer, pool_probe)
    from x2robot_dataset_v2.streaming.scheduler.ingest import (
        IngestConfig, IngestPipeline)
    from x2robot_dataset_v2.streaming.scheduler.service import (
        SchedulerService)
    from x2robot_dataset_v2.streaming.scheduler.snapshot import (
        SnapshotManager)
    from x2robot_dataset_v2.streaming.scheduler.state import (
        SchedulerState, SnapshotFormatError)

    cache_path = os.environ.get("X2ROBOT_EXPANDED_MANIFEST_CACHE", "").strip()
    if cache_path and os.path.isfile(cache_path):
        started = time.monotonic()
        spec, manifest = _load_expanded_manifest_cache(cache_path, spec)
        logger.info(
            "expanded manifest cache hit: %s (%d episodes, %.1fs)",
            cache_path, len(manifest), time.monotonic() - started,
        )
    else:
        if spec.sources_cfg is not None:
            spec = _expand_sources(spec)   # rank0 only: listdir + split
        manifest = build_manifest(spec)
        if cache_path:
            started = time.monotonic()
            _save_expanded_manifest_cache(cache_path, spec, manifest)
            logger.info(
                "expanded manifest cache saved: %s (%.1fs)",
                cache_path, time.monotonic() - started,
            )
    backend = _build_backend(spec)
    window_cfg = (dict((dataset_cfg or {}).get("window") or {})
                  if anchor_mode == "event" else None)
    task_name_fn = (lambda ep: manifest.task_name(
        int(manifest.task_of[ep])))
    # posix local pool: the step-3 probe reads the local SSD copy ensure
    # made, not the cold source (removes 45-85s of cold first-touch IO).
    # The juicefs backend has no local pool -> None (reads the source).
    _bp = dict(spec.backend_params)
    local_pool = ((str(_bp["src_root"]), str(_bp["buffer_dir"]))
                  if spec.buffer_backend == "posix"
                  and _bp.get("src_root") and _bp.get("buffer_dir")
                  else None)
    probe = X2EpisodeProbe(
        cam_mapping=spec.cam_mapping,
        task_name_fn=task_name_fn,
        filter_chain=filter_chain,
        episode_type=spec.episode_type,
        anchor_mode=anchor_mode,
        window_cfg=window_cfg,
        task_attrs=spec.task_attrs,
        topic_cfgs=spec.topic_cfgs,
        data_config=dataset_cfg,
        local_pool=local_pool)
    catalog_active = False
    cat_cfg = dict((dataset_cfg or {}).get("shared_episode_catalog") or {})
    if anchor_mode == "event" and cat_cfg.get("enabled"):
        # cost-cache: paths in the catalog read the event table
        # directly (sub-ms); uncatalogued paths fall back to the live probe
        # above (incremental data is filtered as usual).  Any failure
        # degrades to live — the catalog is an accelerator, not an
        # availability dependency
        try:
            from x2robot_dataset_v2.samplers.shared_episode_catalog import (
                SharedEpisodeCatalog)
            from x2robot_dataset_v2.samplers.shared_episode_catalog_config \
                import SharedEpisodeCatalogConfig
            from x2robot_dataset_v2.streaming.probe import CatalogEventProbe
            cconf = SharedEpisodeCatalogConfig.from_dataset_cfg(
                {"shared_episode_catalog": cat_cfg})
            # dataset_cfg: the opener refuses a catalog exported under other
            # source lists / exclude files / av_sync table / action keys
            # (<manifest>.export.json sidecar), same as the indexed path
            doc = cconf.load_manifest(
                split="train", config_path=None, dataset_cfg=dataset_cfg
            )
            cats = [SharedEpisodeCatalog(s["catalog_root"])
                    for s in doc["sources"]]
            # catalog_only: the catalog is the complete survivor set of the
            # build-time filter chain, so uncatalogued = filtered out long
            # ago; at production scale a live fallback would push masses of
            # uncatalogued entries through the cold probe and stall the cold
            # fill.  So uncatalogued is rejected in phase-A screening (zero
            # stat/ensure/probe) and the ingest chain is down to ensure.
            catalog_only = bool(cat_cfg.get("catalog_only", False))
            probe = CatalogEventProbe(
                catalogs=cats, window_cfg=window_cfg,
                cam_mapping=spec.cam_mapping,
                task_name_fn=task_name_fn,
                fallback=(None if catalog_only else probe),
                episode_type=spec.episode_type,
                catalog_only=catalog_only,
                task_attrs=spec.task_attrs,
                topic_cfgs=spec.topic_cfgs,
                data_config=dataset_cfg)
            catalog_active = True
            logger.info("event probe: shared catalog read-through enabled"
                        "(%d source(s), uncatalogued paths: %s)",
                        len(cats),
                        "rejected in phase A (catalog_only)" if catalog_only
                        else "fallback live")
        except Exception:
            logger.exception("shared catalog failed to open — degrading to the live probe"
                             "(functionally unaffected; ingest filter cost goes back up)")

    ratios = manifest.ratios

    # resume-or-fresh: restore if the snapshot dir has one (full recovery after kill -9), else start fresh
    snap_dir = spec.scheduler.get("snapshot_dir")
    mismatch = str(spec.scheduler.get("snapshot_mismatch", "raise"))
    if mismatch not in _SNAPSHOT_MISMATCH_POLICIES:
        raise ValueError(
            f"scheduler.snapshot_mismatch must be one of "
            f"{sorted(_SNAPSHOT_MISMATCH_POLICIES)}, got {mismatch!r}")
    snap = None
    state = None
    training_payload = None
    if training_checkpoint:
        from x2robot_dataset_v2.streaming.checkpoint_io import (
            load_streaming_training_checkpoint)
        # The embedded factory validates its complete streaming sub-checkpoint.
        # The Trainer additionally preflights the parent's whole-training
        # publication marker before model/optimizer/RNG mutation.
        state, training_payload = load_streaming_training_checkpoint(
            training_checkpoint,
            dataset_identity=_snapshot_identity(manifest, anchor_mode))
    if snap_dir:
        fp_path = os.path.join(str(snap_dir), "manifest.fp")
        fp_new = _snapshot_identity(manifest, anchor_mode)
        os.makedirs(str(snap_dir), exist_ok=True)
    if snap_dir and not training_checkpoint:
        snap = SnapshotManager(
            str(snap_dir),
            interval_s=float(spec.scheduler.get("snapshot_interval_s", 240)),
            keep_n=int(spec.scheduler.get("snapshot_keep_n", 3)))
        snaps = SnapshotManager.snapshots(str(snap_dir))
        if snaps:
            # identity gate: snapshots index episodes by integer; resuming
            # with a changed manifest silently binds indices to other
            # episodes (used sets / byte accounting all wrong, no error).
            # Fingerprint mismatch = refuse to start, make the config decide.
            fp_old = None
            try:
                with open(fp_path) as f:
                    fp_old = f.read().strip()
            except OSError:
                pass
            if fp_old is None:
                logger.warning(
                    "resume: %s has no manifest.fp (writing it failed last time) — cannot "
                    "verify manifest identity, resuming anyway; make sure the manifest is unchanged",
                    snap_dir)
            elif fp_old != fp_new and mismatch == "fresh":
                # a live-enumerated corpus grows between job starts (new
                # episode directories land at any time), so the fingerprint
                # changes every time; snapshot_mismatch: fresh says so: the
                # old snapshots are archived in a subdirectory, this start is fresh
                stale = _archive_snapshots(str(snap_dir), snaps, fp_path)
                logger.warning(
                    "resume: the %d snapshot(s) in %s belong to another manifest "
                    "(snapshot %s vs config %s) -- snapshot_mismatch=fresh: moved to "
                    "%s, starting fresh (used set / resident set from zero)",
                    len(snaps), snap_dir, fp_old, fp_new, stale)
                snaps = []
            elif fp_old != fp_new:
                raise ValueError(
                    f"snapshot_dir {snap_dir} belongs to another manifest "
                    f"(snapshot {fp_old} vs config {fp_new}) — resuming would silently "
                    "bind episode indices wrong. Use another snapshot_dir for a new task "
                    "list; to really discard progress, empty the dir and restart; a "
                    "deployment whose manifest grows (live enumeration) sets "
                    "scheduler.snapshot_mismatch: fresh")
            # try from the newest back: the latest may be truncated (disk full etc.)
            for path in reversed(snaps):
                try:
                    state = SchedulerState.load(path)
                    logger.info("resume scheduler state from %s", path)
                    break
                except SnapshotFormatError:
                    raise      # an older format: falling back would start fresh silently
                except Exception:
                    logger.exception(
                        "snapshot %s failed to load, falling back to the previous one", path)
            if state is None:
                logger.warning("no usable snapshot — starting fresh (usage progress "
                               "from zero, historic used sets lost)")
    if state is None:
        state = SchedulerState(
            manifest.task_of, np.asarray(ratios, dtype=np.float64),
            spec.buffer_bytes,
            rng_seed=int(spec.scheduler.get("rng_seed", 0)),
            est_ep_bytes=spec.est_ep_bytes,
            lease_ttl_s=float(spec.scheduler.get("lease_ttl_s", 900.0)))
    else:
        # resume keeps the snapshot's watermark (no hot tuning) — a new
        # config value silently doesn't apply; at least say so in the log
        if int(state.buffer_bytes) != int(spec.buffer_bytes):
            logger.warning(
                "resume: buffer.size_bytes config=%d snapshot=%d — the snapshot value "
                "applies; a new watermark needs a fresh start", spec.buffer_bytes,
                state.buffer_bytes)
    if snap_dir:
        # (re)write the fingerprint only once the state is final: no raise
        # above can stamp the new fingerprint first
        try:
            with open(fp_path, "w") as f:
                f.write(fp_new)
        except OSError:
            logger.warning("failed to write manifest.fp (the next resume loses one "
                           "identity check)", exc_info=True)

    icfg = IngestConfig(
        oversize_alpha=float(spec.scheduler.get("oversize_alpha", 0.25)),
        oversize_min_bytes=int(float(
            spec.scheduler.get("oversize_min_bytes", 0))),
        swap_hysteresis_s=float(
            spec.scheduler.get("swap_hysteresis_s", 600.0)),
        max_swaps_per_step=int(spec.scheduler.get("max_swaps_per_step", 64)),
        probe_workers=int(spec.scheduler.get("probe_workers", 4)),
        max_inflight=int(spec.scheduler.get("max_inflight", 8)),
        drop_workers=int(spec.scheduler.get("drop_workers", 4)),
        resident_ttl_s=float(
            spec.scheduler.get("resident_ttl_s", float("inf"))),
        # a live probe of a big episode (long trajectory JSON + strict
        # static frames) can take 1-2 minutes; the 60s default times out and
        # three strikes drop the pool to in-thread mode.  Live mode should
        # set 300s; catalog mode's lookups never need it.
        probe_timeout_s=float(spec.scheduler.get("probe_timeout_s", 60.0)))
    pool_init = None
    if icfg.probe_workers > 0 and not catalog_active:
        # children rebuild the FilterChain through the shared component
        # factory (no decision drift); pass None without a filters config
        # to skip the rebuild.  No pool with catalog read-through: the
        # probe is an mmap lookup (sub-ms) and the pool's spawn/torch cost
        # is pure loss; the live fallback serves only incremental
        # uncatalogued paths, few enough for in-thread
        child_cfg = dataset_cfg if (dataset_cfg or {}).get("filters") else None
        pool_init = (pool_probe, pool_initializer,
                     (spec.cam_mapping, spec.episode_type, child_cfg,
                      10, anchor_mode, window_cfg, spec.task_attrs,
                      local_pool, spec.topic_cfgs, dataset_cfg))
    pipe = IngestPipeline(state, backend, manifest, probe, icfg,
                          probe_pool_init=pool_init)
    names = [manifest.task_name(t) for t in range(manifest.n_tasks)]
    types_by_name = dict(zip(spec.task_names, task_types(spec)))
    layouts = pack_layouts(spec, dataset_cfg)
    class_by_name = (dict(zip(spec.task_names, (k[0] for k in layouts)))
                     if layouts is not None else None)
    layout_by_name = (dict(zip(spec.task_names, layouts))
                      if layouts is not None else None)
    world_size = sync_world_size(spec)
    # pack size: the sampler's frame budget and segment cap; the scheduler
    # divides the budget by the measured event cost unless pack_events is
    # set.  Start gate: "auto" = ranks x packs dealt ahead x events per pack
    # in pack mode (off in batch mode), a number = that many resident
    # episodes, 0 = off
    sampler = (dataset_cfg or {}).get("sampler") or {}
    pack_events = spec.scheduler.get("pack_events")
    warmup = spec.scheduler.get("warmup_resident_eps", "auto")
    if warmup == "auto":
        warmup = None if layouts is not None else 0
    order = {n: i for i, n in enumerate(spec.task_names)}
    balance = (dict(spec.balance, inventory=[
        spec.balance["inventory"][order[n]] for n in names])
               if spec.balance is not None else None)
    service_kwargs = dict(
        host="0.0.0.0",
        ingest_interval_s=float(
            spec.scheduler.get("ingest_interval_s", 1.0)),
        lease_max_anchors=int(
            spec.scheduler.get("lease_max_anchors", 16)),
        snapshot=snap,
        frames_budget_total=(sum(spec.frames_budget.values())
                             if spec.frames_budget else None),
        # phase-A events to correct online by observed survival
        # (event anchors with an events budget only)
        events_by_task=(
            [spec.frames_budget[n] for n in names]
            if anchor_mode == "event" and spec.budget_unit == "events"
            and spec.frames_budget else None),
        task_types=[types_by_name[n] for n in names],
        balance=balance,
        task_classes=([class_by_name[n] for n in names]
                      if class_by_name is not None else None),
        # pack layout groups: the scheduler allocates packs by group
        task_layouts=([layout_by_name[n] for n in names]
                      if layouts is not None else None),
        pack_events=(float(pack_events) if pack_events is not None
                     else None),
        pack_budget_frames=int(
            sampler.get("segment_pack_budget_frames", 0) or 0),
        max_segments=int(sampler.get("max_segments_per_sample")
                         or sampler.get("batch_size") or 0),
        queue_depth=descriptor_queue_depth(spec),
        warmup_resident_eps=(None if warmup is None else int(warmup)),
        warmup_max_s=float(spec.scheduler.get("warmup_max_s", 3600.0)),
        # pack mode shares leases by default: exclusive ones pin an episode
        # per in-flight event, most of the buffer at production rank counts;
        # batch mode keeps them exclusive (a batch is B distinct episodes,
        # across ranks too)
        shared_leases=bool(spec.scheduler.get("shared_leases",
                                              layouts is not None)),
        pack_sync_timeout_s=float(
            spec.scheduler.get("pack_sync_timeout_s", 600.0)),
        auth_token=auth_token,
        world_size=world_size)

    def _service(bind_port: int) -> SchedulerService:
        return SchedulerService(state, manifest, pipe, port=bind_port,
                                **service_kwargs)

    svc = _service(port)
    if training_payload is not None:
        svc.restore_training_checkpoint(training_payload["scheduler"])
    try:
        svc.start()
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or port == 0:
            raise
        # Host-network jobs can occupy MASTER_PORT+1. Share the actual
        # ephemeral URL with every rank through share_scheduler_url.
        logger.warning("scheduler port %d is in use on this host (%s); binding "
                       "an ephemeral port instead", port, exc)
        svc = _service(0)
        if training_payload is not None:
            # Service-local quiescence, pack rounds and lease timing are not
            # held in SchedulerState. Reapply the exact payload on retry.
            svc.restore_training_checkpoint(training_payload["scheduler"])
        svc.start()
    # with port=0 (ephemeral) the real port is known only after start —
    # build the URL from svc.port or clients connect to :0 forever
    url = f"http://{master_addr}:{svc.port}"
    logger.info("scheduler bootstrapped on %s (rank0)", url)
    return url, svc


def share_scheduler_url(url: str, rank: int, dataset_cfg: Optional[Dict[str, Any]]) -> str:
    """The scheduler URL every rank should use: rank 0's actual one.

    With a torch.distributed process group up (training under torchrun), rank 0
    broadcasts the URL it bound -- MASTER_PORT+1 normally, an ephemeral port when
    that was taken -- and the other ranks' conventional guess is replaced. Without
    a group (single process, tools, tests) the guess stands. Skipped when the
    dataset config disables distributed discovery (producer-only ranks that never
    build the dataset would otherwise hang the collective).
    """
    from x2robot_dataset_v2.samplers.frame_index import (
        _runtime_option, distributed_collectives_available)
    if bool(_runtime_option(dataset_cfg, "disable_distributed_discovery", False)):
        return url
    if not distributed_collectives_available():
        return url
    import torch.distributed as dist
    if dist.get_world_size() <= 1:
        return url
    holder = [url if rank == 0 else None]
    dist.broadcast_object_list(holder, src=0)
    shared = str(holder[0])
    if rank != 0 and shared != url:
        logger.info("scheduler URL from rank0: %s (convention said %s)", shared, url)
    return shared


def build_streaming_from_cfg(dataset_cls, cfg: Dict[str, Any], *,
                             config_dir: str, split: str, is_train: bool,
                             training_checkpoint: str | None = None):
    """from_config's streaming dispatch target: returns (dataset, None)."""
    if split != "train":
        raise NotImplementedError(
            "streaming serves train only for now; val is small, use a separate "
            "indexed config for it")
    comps = dataset_cls._components_from_cfg(cfg)
    spec = parse_streaming_spec(cfg, config_dir)

    # the anchor mode follows the window strategy's declaration
    # (event_window.single_anchor=True): anchor = event index, the probe
    # takes the slice path and produces an event table
    anchor_mode = ("event"
                   if getattr(comps["strategy"], "single_anchor", False)
                   else "frame")

    # vga_packing -> client-side event pack dealing; contract checks moved up to assembly
    sampler_cfg = dict(cfg.get("sampler") or {})
    client_kwargs = dict(spec.client)
    # a dataset parameter, not a LeaseClient one (see descriptor_queue_depth)
    client_kwargs.pop("descriptor_queue_depth", None)
    if sampler_cfg.get("type") == "vga_packing":
        if anchor_mode != "event":
            raise ValueError(
                "sampler.type=vga_packing needs event anchors (window.type="
                "event_window) — packing on frame anchors is undefined")
        budget = int(sampler_cfg.get("segment_pack_budget_frames", 0) or 0)
        if budget <= 0:
            raise NotImplementedError(
                "streaming supports only budget-mode vga_packing"
                "(segment_pack_budget_frames > 0); fixed-K mode is deferred")
        if sampler_cfg.get("consecutive_event_sampling"):
            raise NotImplementedError(
                "consecutive_event_sampling (temporal packs within one episode) conflicts "
                "with streaming's live sampling; 2608 configs set it false; support is a later MR")
        # the max_segments default shares its source with the epilogue
        # contract (batch_size): with two different defaults, omitting the
        # key makes the epilogue raise and the worker crash
        client_kwargs.update(
            deal_mode="pack", pack_budget_frames=budget,
            max_segments=int(
                sampler_cfg.get("max_segments_per_sample")
                or sampler_cfg.get("batch_size") or 1),
            pack_class_sync=True)
        action_params = ((cfg.get("processors") or {}).get("action") or {}
                         ).get("params") or {}
        client_kwargs["action_num_views"] = int(
            action_params.get("action_num_views", 3))
        # Wan VAE temporal-stride contract: event count
        # ≡ 1 (mod 4).  Configured via streaming.client.pack_count_congruence
        # ([4,1]), unconstrained by default — the contract belongs to the
        # model family and is declared explicitly by the training config
        cong = client_kwargs.get("pack_count_congruence")
        if cong is not None:
            client_kwargs["pack_count_congruence"] = tuple(
                int(x) for x in cong)
    if spec.frames_budget is not None:
        want_unit = "events" if anchor_mode == "event" else "frames"
        if spec.budget_unit != want_unit:
            raise ValueError(
                f"budget unit vs anchor mode mismatch: anchor_mode={anchor_mode} needs "
                f"tasks[].{want_unit} (ΣF and delivered must share a unit for the epoch axis; "
                f"currently {spec.budget_unit}, dividing events by frames slows the τ(t) "
                "warmup by 1-2 orders of magnitude)")

    # The write-endpoint token comes from env only (like JFS_TOKEN: never in
    # config/git); torchrun hands every rank the same value.  Unset = trust
    # the job network
    auth_token = os.environ.get("X2ROBOT_STREAM_TOKEN", "")
    client_kwargs["auth_token"] = auth_token
    rank = int(os.environ.get("RANK", "0"))
    master_addr = str(spec.scheduler.get(
        "master_addr", os.environ.get("MASTER_ADDR", "127.0.0.1")))
    master_port = int(os.environ.get("MASTER_PORT", _DEF_MASTER_PORT))
    try:
        boot_kwargs = dict(rank=rank, master_addr=master_addr,
                           master_port=master_port, anchor_mode=anchor_mode,
                           auth_token=auth_token,
                           training_checkpoint=training_checkpoint)
        if rank == 0 and spec.scheduler.get("separate_process", False):
            if training_checkpoint:
                raise NotImplementedError(
                    "Separate-process exact checkpoint restore requires its "
                    "coordinator RPC; an ordinary crash snapshot is not a substitute")
            from x2robot_dataset_v2.streaming.scheduler.process import (
                bootstrap_scheduler_process)
            url, svc = bootstrap_scheduler_process(spec, cfg, **boot_kwargs)
        else:
            url, svc = bootstrap_scheduler(
                spec, comps["filter_chain"], cfg, **boot_kwargs)
    except Exception:
        if rank == 0 and _env_int("WORLD_SIZE", 1) > 1:
            # multi-process training only (single process / tests raise as
            # usual).  The scheduler is the job's single point of failure:
            # if rank0 fails to start but hangs in the trainer's finally
            # cleanup, the other ranks retry /lease forever.  A hard exit
            # lets torchrun kill the siblings and the job end non-zero.
            logger.critical("streaming scheduler bootstrap failed on rank0 — "
                            "aborting the job (other ranks cannot proceed)",
                            exc_info=True)
            logging.shutdown()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)
        raise

    url = share_scheduler_url(url, rank, cfg)

    from x2robot_dataset_v2.streaming.dataset import X2RobotStreamingDataset
    ds = X2RobotStreamingDataset(
        scheduler_url=url,
        node_id=f"{socket.gethostname()}:{rank}",
        task_names=spec.task_names,
        target_ratios=spec.task_ratios,
        task_types=task_types(spec),
        batch_size=spec.batch_size,
        descriptor_queue_depth=descriptor_queue_depth(spec),
        client_kwargs=client_kwargs,
        decoder=comps["decoder"],
        processors=comps["processors"],
        window_strategy=comps["strategy"],
        config=cfg,
        is_train=is_train,
        pipeline=comps["pipeline_order"],
    )
    ds.window_config = comps["window_cfg"]
    # bad-sample tolerance (the same wiring as indexed from_config; without
    # it one malformed episode crashes the worker and the whole job).  In
    # pack semantics _BadSample is removed from the pack by
    # materialize_batch (no cross-index retry).
    from x2robot_dataset_v2.datasets.x2robot_dataset import (
        _apply_bad_sample_tolerance_cfg)
    _apply_bad_sample_tolerance_cfg(ds, cfg, config_dir)
    # Local-pool read path: with a posix job-private buffer, hand the sampler
    # loop the (src_root, buffer_dir) map so each leased episode.path is
    # rewritten to its local-SSD copy before _materialize -> mp4 decode +
    # report/instruction/meta JSON all read the local pool, not shared JFS.
    # (ensure already copies the whole episode dir; juicefs keeps source paths.)
    if spec.buffer_backend == "posix":
        _bp = dict(spec.backend_params)
        ds._local_pool = (os.path.abspath(str(_bp["src_root"])),
                          os.path.abspath(str(_bp["buffer_dir"])))
    # epilogue (vga_packing's ragged collate hook takes effect here): the
    # same assembly as indexed from_config (contract merge +
    # window_strategy injection)
    epi_cfg = (comps.get("processors_cfg") or {}).get("epilogue")
    if epi_cfg:
        from x2robot_dataset_v2.datasets.x2robot_dataset import (
            _resolve_vga_packing_contract)
        from x2robot_dataset_v2.processors.epilogue import EpilogueProcessor
        epi_cfg = _resolve_vga_packing_contract(sampler_cfg, epi_cfg)
        ds.epilogue = EpilogueProcessor.from_config(
            epi_cfg, window_strategy=comps["strategy"])
    # rank0 holds the scheduler handle: its lifetime is independent of the
    # dataset (other ranks still use it); at the end of training rank0
    # calls ds.scheduler_service.stop() explicitly (writes a final snapshot)
    ds.scheduler_service = svc
    ds.training_checkpoint_payload = training_checkpoint
    ds.frames_budget = spec.frames_budget       # ΣF = epoch progress axis
    return ds, None
