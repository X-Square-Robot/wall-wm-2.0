"""MotEpisodeAnchorSampler: n = clip(ceil(len / stride), 1, max) anchors per
episode per epoch, stratified inside the episode, re-drawn every epoch."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from x2robot_dataset_v2.samplers.frame_sampler import SAMPLER_REGISTRY, BaseSampler
from x2robot_dataset_v2.samplers.mot_episode_anchor_sampler import (
    MotEpisodeAnchorSampler,
)
from x2robot_dataset_v2.samplers.task_balance import PowerLawBalance

STRIDE = 64
MAX_ANCHORS = 32
# (length, task): 10 -> 1 anchor, 64 -> 1, 65 -> 2, 640 -> 10, 5000 -> 32 (cap)
EPISODES: List[Tuple[int, str]] = [
    (10, "a"), (64, "a"), (65, "a"), (640, "b"), (5000, "b"), (200, "c"),
]
EXPECTED_ANCHORS = [1, 1, 2, 10, 32, 4]


def _ep(path: str, n: int, task: str) -> Episode:
    return Episode(
        path=path, num_frames=n, st_frame=0, ed_frame=n, length=n,
        episode_type="domain_x", task_name=task, cam_mapping={"cam0": "cam0"},
    )


def _make(task_balance=None, num_replicas=1, rank=0, seed=7, **kw) -> MotEpisodeAnchorSampler:
    eps = [_ep(f"/data/ep{i}", n, t) for i, (n, t) in enumerate(EPISODES)]
    src = DataSource("default", X2RobotFrameIndex(eps))
    return MotEpisodeAnchorSampler(
        sources=[src], batch_size=1, task_balance=task_balance, seed=seed,
        num_replicas=num_replicas, rank=rank, anchor_stride=STRIDE,
        max_anchors_per_episode=MAX_ANCHORS, **kw,
    )


def _episode_table(s: MotEpisodeAnchorSampler) -> List[Tuple[int, int, int]]:
    """[(global start, real length, n_anchors)] over every episode of every task."""
    rows = []
    for tr in s._task_ranges:
        real = s._real_lengths[tr.task]
        for i in range(tr.num_episodes):
            rows.append((int(tr.starts[i]), int(real[i]), int(tr.lengths[i])))
    return sorted(rows)


def _locate(rows, frame: int) -> Tuple[int, int, int]:
    for start, length, n in rows:
        if start <= frame < start + length:
            return start, length, n
    raise AssertionError(f"frame {frame} belongs to no episode")


def test_anchor_counts_follow_formula():
    s = _make()
    assert [s.anchors_per_episode(n) for n, _ in EPISODES] == EXPECTED_ANCHORS
    assert sorted(n for _, _, n in _episode_table(s)) == sorted(EXPECTED_ANCHORS)
    assert s.total_anchors == sum(EXPECTED_ANCHORS)
    assert len(s) == sum(EXPECTED_ANCHORS)


def test_epoch_covers_every_stratum_once():
    s = _make()
    rows = _episode_table(s)
    frames = list(iter(s))
    assert len(frames) == sum(EXPECTED_ANCHORS)
    per_ep: Dict[int, List[int]] = defaultdict(list)
    for f in frames:
        start, length, n = _locate(rows, f)
        per_ep[start].append(f - start)
    for start, length, n in rows:
        offs = sorted(per_ep[start])
        assert len(offs) == n, (start, length, n, offs)
        for k, off in enumerate(offs):
            lo = int(k * length / n)
            hi = int((k + 1) * length / n)
            assert lo <= off < max(hi, lo + 1), (start, length, n, k, off)
            assert 0 <= off < length


def test_anchors_move_between_epochs_but_counts_do_not():
    s = _make()
    rows = _episode_table(s)
    e0 = list(iter(s))
    s.set_epoch(1)
    e1 = list(iter(s))
    assert len(e0) == len(e1)
    ep_of = lambda f: _locate(rows, f)[0]
    assert Counter(map(ep_of, e0)) == Counter(map(ep_of, e1))
    # the 5000-frame episode has 32 anchors: with fresh jitter the offset sets differ
    big = next(start for start, length, _ in rows if length == 5000)
    o0 = sorted(f - big for f in e0 if ep_of(f) == big)
    o1 = sorted(f - big for f in e1 if ep_of(f) == big)
    assert o0 != o1
    assert set(e0) != set(e1)


def test_deterministic_for_same_seed_and_epoch():
    a = list(iter(_make(seed=3)))
    b = list(iter(_make(seed=3)))
    c = list(iter(_make(seed=4)))
    assert a == b
    assert a != c


def test_ranks_partition_the_epoch():
    total = sum(EXPECTED_ANCHORS)  # 50: even, so no padding duplicates
    r0 = list(iter(_make(num_replicas=2, rank=0)))
    r1 = list(iter(_make(num_replicas=2, rank=1)))
    assert len(r0) == len(r1) == total // 2
    full = list(iter(_make()))
    assert Counter(r0) + Counter(r1) == Counter(full)


def test_power_law_budget_is_in_anchors():
    s = _make(task_balance=PowerLawBalance(alpha=0.3))
    avail = {tr.task: tr.total_frames for tr in s._task_ranges}
    assert avail == {"a": 4, "b": 42, "c": 4}
    budget = sum(avail.values())
    w = {t: n ** 0.3 for t, n in avail.items()}
    W = sum(w.values())
    expected = {t: min(max(1, round(budget * w[t] / W)), avail[t]) for t in avail}
    assert s._compute_targets() == expected
    assert len(s) == sum(expected.values())
    frames = list(iter(s))
    rows = _episode_table(s)
    task_of_start = {int(tr.starts[i]): tr.task for tr in s._task_ranges for i in range(tr.num_episodes)}
    got = Counter(task_of_start[_locate(rows, f)[0]] for f in frames)
    assert got == expected


def test_registered_and_from_config():
    assert SAMPLER_REGISTRY["mot_episode_anchor"] is MotEpisodeAnchorSampler
    eps = [_ep(f"/data/ep{i}", n, t) for i, (n, t) in enumerate(EPISODES)]
    src = DataSource("default", X2RobotFrameIndex(eps))
    s = BaseSampler.from_config([src], {
        "type": "mot_episode_anchor", "batch_size": 4, "seed": 1,
        "anchor_stride": 16, "max_anchors_per_episode": 8,
        "task_balance": {"type": "power_law", "params": {"alpha": 0.3}},
        "num_replicas": 1, "rank": 0,
    })
    assert isinstance(s, MotEpisodeAnchorSampler)
    assert s.anchor_stride == 16 and s.max_anchors_per_episode == 8
    assert s.batch_size == 4
    assert [s.anchors_per_episode(n) for n, _ in EPISODES] == [1, 4, 5, 8, 8, 8]


@pytest.mark.parametrize("bad", [{"anchor_stride": 0}, {"max_anchors_per_episode": 0}])
def test_rejects_bad_params(bad):
    with pytest.raises(ValueError):
        kw = {"anchor_stride": STRIDE, "max_anchors_per_episode": MAX_ANCHORS}
        kw.update(bad)
        eps = [_ep("/data/ep0", 100, "a")]
        MotEpisodeAnchorSampler(
            sources=[DataSource("default", X2RobotFrameIndex(eps))],
            num_replicas=1, rank=0, **kw,
        )
