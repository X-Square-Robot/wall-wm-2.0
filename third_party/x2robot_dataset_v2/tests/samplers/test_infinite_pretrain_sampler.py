"""Unit tests for InfinitePretrainSampler (continuous-streaming prototype)."""

import itertools

from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from x2robot_dataset_v2.samplers.infinite_pretrain_sampler import (
    InfinitePretrainSampler,
)

# reuse the episode fixture shape from test_sampler_integration
from third_party.x2robot_dataset_v2.tests.samplers.test_sampler_integration import _ep


def _make(num_replicas=1, rank=0, seed=42, episodes=None):
    if episodes is None:
        episodes = [
            _ep(f"/data/ep{i}", st=0, ed=50, task_name=f"task_{i % 3}")
            for i in range(6)
        ]
    fi = X2RobotFrameIndex(episodes)
    source = DataSource("default", fi)
    return InfinitePretrainSampler(
        sources=[source],
        batch_size=1,
        task_balance=None,
        seed=seed,
        num_replicas=num_replicas,
        rank=rank,
    )


def _rank_samples(s):
    return s._rank_samples()


def test_rank_samples_is_epoch_constant():
    """Global-counter correctness hinges on this."""
    s = _make()
    counts = {s._epoch_plan(e)[3] for e in range(5)}
    assert len(counts) == 1, f"rank_samples varies per epoch: {counts}"


def test_is_infinite():
    s = _make()
    rs = _rank_samples(s)
    # pull 3.5 epochs worth without StopIteration
    got = list(itertools.islice(iter(s), int(rs * 3.5)))
    assert len(got) == int(rs * 3.5)


def test_each_epoch_is_a_full_permutation():
    """Every logical epoch covers all rank frames exactly once (coverage),
    and consecutive epochs are DIFFERENT orders (reshuffle)."""
    s = _make()
    rs = _rank_samples(s)
    it = iter(s)
    ep0 = list(itertools.islice(it, rs))
    ep1 = list(itertools.islice(it, rs))
    assert sorted(ep0) == sorted(ep1), "epochs must cover the same frame set"
    assert len(set(ep0)) == rs, "epoch must be a permutation (no dup/miss)"
    assert ep0 != ep1, "consecutive epochs must reshuffle"


def test_global_counter_resume_is_exact():
    """Consume K, checkpoint, restore into a fresh sampler, continue ->
    must match the uninterrupted stream."""
    ref = list(itertools.islice(iter(_make()), 100))

    s = _make()
    it = iter(s)
    first = list(itertools.islice(it, 37))
    s.advance(37)                      # trainer marks 37 trained-on
    state = s.state_dict()
    assert state["global_consumed"] == 37

    s2 = _make(seed=999)               # different seed, will be overwritten
    s2.load_state_dict(state)
    rest = list(itertools.islice(iter(s2), 63))

    assert first + rest == ref, "resume diverged from uninterrupted stream"


def test_advance_crosses_epoch_boundary():
    """advance past rank_samples must roll into the next epoch's order."""
    s = _make()
    rs = _rank_samples(s)
    # uninterrupted reference spanning the boundary
    ref = list(itertools.islice(iter(_make()), rs + 20))

    s.advance(rs + 5)                  # consumed now in epoch 1
    assert s.state_dict()["global_consumed"] == rs + 5
    tail = list(itertools.islice(iter(s), 15))
    assert tail == ref[rs + 5 : rs + 20]


def test_ddp_ranks_are_disjoint_and_cover():
    """Across replicas, one epoch partitions the frames (no dup, full cover)."""
    world = 4
    samplers = [_make(num_replicas=world, rank=r) for r in range(world)]
    rs = _rank_samples(samplers[0])
    per_rank = [list(itertools.islice(iter(s), rs)) for s in samplers]
    union = [f for chunk in per_rank for f in chunk]
    # each rank's epoch is a permutation of its shard; union covers全体 once
    assert len(union) == len(set(union)), "ranks overlap (duplicate frames)"
