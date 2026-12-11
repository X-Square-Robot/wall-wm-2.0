"""Camera-compatible grouping for the fixed-K VGA packing sampler."""

import random
from types import SimpleNamespace

import pytest

from x2robot_dataset_v2.samplers import (
    SAMPLER_REGISTRY,
    VGAPackingSampler,
    X2RobotSampler,
)


class _Context:
    def __init__(self, episodes, sources):
        self.episodes = episodes
        self.sources = sources

    def resolve_episode(self, tagged_idx):
        return self.episodes[tagged_idx], 0

    def get_source_name(self, tagged_idx):
        return self.sources[tagged_idx]


def _sampler(*, drop_last=True):
    sampler = object.__new__(VGAPackingSampler)
    sampler._batch_size = 2
    sampler._seed = 42
    sampler._rank = 0
    sampler.epoch = 0
    sampler.packing_drop_last = drop_last
    sampler.segment_pack_budget_frames = 0
    sampler.max_segments_per_sample = 2
    sampler.consecutive_event_sampling = False
    sampler.consecutive_stride = None
    sampler.consecutive_anchor_balanced = False
    sampler.distributed_pack_sharding = "round_robin"
    sampler._packing_window_strategy = None
    sampler._context = _Context(
        episodes={
            0: SimpleNamespace(
                cam_mapping={"leftImg": "left", "faceImg": "face"},
                task_name="a",
            ),
            1: SimpleNamespace(
                cam_mapping={"rightImg": "right", "faceImg": "face"},
                task_name="b",
            ),
            2: SimpleNamespace(
                cam_mapping={"faceImg": "face", "leftImg": "left"},
                task_name="c",
            ),
            3: SimpleNamespace(
                cam_mapping={"faceImg": "face", "rightImg": "right"},
                task_name="d",
            ),
            4: SimpleNamespace(
                cam_mapping={"faceImg": "face", "leftImg": "left"},
                task_name="e",
            ),
        },
        sources={idx: "source" for idx in range(5)},
    )
    return sampler


def _assert_every_pack_is_compatible(sampler, indices):
    for start in range(0, len(indices), sampler.batch_size):
        pack = indices[start : start + sampler.batch_size]
        assert len(pack) == sampler.batch_size
        keys = [sampler._camera_compatibility_key(idx) for idx in pack]
        assert len(set(keys)) == 1


def test_vga_packing_sampler_drops_each_incompatible_tail() -> None:
    sampler = _sampler(drop_last=True)
    grouped = sampler._group_camera_compatible_packs([0, 1, 2, 3, 4])

    # face+left has three samples and drops one; face+right has a full pair.
    assert len(grouped) == 4
    _assert_every_pack_is_compatible(sampler, grouped)


def test_vga_packing_sampler_can_keep_short_compatible_tail() -> None:
    sampler = _sampler(drop_last=False)
    packs = sampler._build_throughput_packs([0, 1, 2, 3, 4])

    assert sorted(len(pack) for pack in packs) == [1, 2, 2]
    for pack in packs:
        keys = [sampler._camera_compatibility_key(idx) for idx in pack]
        assert len(set(keys)) == 1


def test_vga_packing_sampler_is_registered() -> None:
    assert SAMPLER_REGISTRY["vga_packing"] is VGAPackingSampler


def test_camera_key_ignores_raw_name_order() -> None:
    """Same logical views -> same partition, whatever the raw file names."""
    sampler = _sampler()
    sampler.action_num_views = 3
    trio = {"face_view", "left_wrist_view", "right_wrist_view"}
    sampler._context.episodes[0].cam_mapping = {  # x2 / agibot style
        "faceImg": "face_view",
        "leftImg": "left_wrist_view",
        "rightImg": "right_wrist_view",
    }
    sampler._context.episodes[1].cam_mapping = {  # robomind_franka style
        "camera_left": "left_wrist_view",
        "camera_right": "right_wrist_view",
        "camera_top": "face_view",
    }
    sampler._context.episodes[2].cam_mapping = {  # robocoin style
        "wrist_left_rgb": "left_wrist_view",
        "head_rgb": "face_view",
        "wrist_right_rgb": "right_wrist_view",
    }
    keys = {sampler._camera_compatibility_key(idx) for idx in (0, 1, 2)}
    assert len(keys) == 1
    (key,) = keys
    assert key[-3:] == ("face_view", "left_wrist_view", "right_wrist_view")
    assert set(key[-3:]) == trio

    # A genuinely different view set still gets its own partition.
    sampler._context.episodes[3].cam_mapping = {
        "move1Img": "move1_view",
        "move2Img": "move2_view",
        "rightImg": "right_wrist_view",
    }
    droid_key = sampler._camera_compatibility_key(3)
    assert droid_key != key
    # canonical order: right_wrist_view precedes move1/move2
    assert droid_key[-3:] == ("right_wrist_view", "move1_view", "move2_view")


def test_vga_packing_rejects_flat_iteration_even_through_parent() -> None:
    sampler = _sampler()
    message = "DataLoader\\(batch_sampler="

    with pytest.raises(RuntimeError, match=message):
        iter(sampler)
    with pytest.raises(RuntimeError, match=message):
        X2RobotSampler.__iter__(sampler)


class _LengthWindow:
    def compute_flat(self, episode, frame_idx, rng=None):
        return list(range(episode.sampled_frames))


def test_vga_packing_config_enables_length_balanced_sharding() -> None:
    sampler = VGAPackingSampler.from_config(
        [],
        {
            "type": "vga_packing",
            "batch_size": 4,
            "distributed_pack_sharding": "length_balanced",
            "_window_strategy": _LengthWindow(),
        },
    )

    assert sampler.distributed_pack_sharding == "length_balanced"


def _budget_sampler(*, consecutive=False, anchor_balanced=False):
    sampler = object.__new__(VGAPackingSampler)
    sampler._batch_size = 4
    sampler._seed = 7
    sampler._rank = 0
    sampler._world_size = 1
    sampler.epoch = 0
    sampler.packing_drop_last = True
    sampler.segment_pack_budget_frames = 14
    sampler.max_segments_per_sample = 3
    sampler.consecutive_event_sampling = consecutive
    sampler.consecutive_stride = None
    sampler.consecutive_anchor_balanced = anchor_balanced
    sampler.distributed_pack_sharding = "round_robin"
    sampler._packing_window_strategy = _LengthWindow()
    specs = {
        0: ("epA", 30, 5),
        1: ("epA", 10, 9),
        2: ("epA", 20, 5),
        3: ("epB", 10, 13),
        4: ("epB", 20, 5),
    }
    sampler._context = _Context(
        episodes={
            idx: SimpleNamespace(
                path=path,
                event_bounds=[start, start + 4],
                no_static_frames=[start],
                iter_st=0,
                st_frame=start,
                cam_mapping={"faceImg": "face"},
                task_name="task",
                sampled_frames=sampled_frames,
            )
            for idx, (path, start, sampled_frames) in specs.items()
        },
        sources={idx: "source" for idx in specs},
    )
    return sampler


def test_budget_packing_uses_variable_k_without_exceeding_frame_cap() -> None:
    sampler = _budget_sampler()
    packs = sampler._build_throughput_packs([0, 1, 2, 3, 4])

    assert [len(pack) for pack in packs] == [2, 1, 1, 1]
    assert [sum(sampler._event_frame_cost(i) for i in pack) for pack in packs] \
        == [14, 5, 13, 5]


def test_consecutive_budget_packing_is_same_episode_and_time_ordered() -> None:
    sampler = _budget_sampler(consecutive=True)
    packs = sampler._build_consecutive_packs([0, 3, 2, 4, 1])

    assert [[i for i in pack] for pack in packs] == [[1, 2], [0], [3], [4]]
    for pack in packs:
        paths = {
            sampler._context.resolve_episode(index)[0].path for index in pack
        }
        starts = [sampler._event_order_key(index)[0] for index in pack]
        assert len(paths) == 1
        assert starts == sorted(starts)
        assert sum(sampler._event_frame_cost(i) for i in pack) <= 14


def test_consecutive_packing_separates_caption_source_timelines() -> None:
    sampler = _budget_sampler(consecutive=True)
    sampler.segment_pack_budget_frames = 100
    sampler.max_segments_per_sample = 20
    specs = {
        0: ("action_caption", 0),
        1: ("human_segment_caption", 0),
        2: ("action_caption", 75),
        3: ("human_segment_caption", 134),
        4: ("action_caption", 160),
    }
    for idx, (caption_source, start) in specs.items():
        episode = sampler._context.episodes[idx]
        episode.path = "same-physical-episode"
        episode.event_caption_source = caption_source
        episode.event_bounds = [start, start + 20]
        episode.no_static_frames = [start]
        episode.st_frame = start
        episode.sampled_frames = 1

    packs = sampler._build_consecutive_packs([0, 1, 2, 3, 4])

    assert packs == [[0, 2, 4], [1, 3]]
    for pack in packs:
        caption_sources = {
            sampler._context.resolve_episode(index)[0].event_caption_source
            for index in pack
        }
        starts = [sampler._event_order_key(index)[0] for index in pack]
        assert len(caption_sources) == 1
        assert all(left < right for left, right in zip(starts, starts[1:]))


def test_consecutive_packing_branches_same_source_duplicate_starts() -> None:
    sampler = _budget_sampler(consecutive=True)
    sampler.segment_pack_budget_frames = 100
    sampler.max_segments_per_sample = 20
    starts = {0: 0, 1: 0, 2: 75}
    for idx, start in starts.items():
        episode = sampler._context.episodes[idx]
        episode.path = "same-physical-episode"
        episode.event_caption_source = "human_segment_caption"
        episode.event_bounds = [start, start + 20 + idx]
        episode.no_static_frames = [start]
        episode.st_frame = start
        episode.sampled_frames = 1

    packs = sampler._build_consecutive_packs([0, 1, 2])

    assert sorted(packs) == [[0, 2], [1]]
    for pack in packs:
        starts_in_pack = [sampler._event_order_key(index)[0] for index in pack]
        assert all(
            left < right
            for left, right in zip(starts_in_pack, starts_in_pack[1:])
        )


def test_anchor_balanced_budget_makes_every_event_a_pack_head() -> None:
    sampler = _budget_sampler(consecutive=True, anchor_balanced=True)
    seen_heads = set()
    for epoch in range(12):
        sampler.epoch = epoch
        packs = sampler._build_consecutive_packs([0, 2, 1])
        # Same two-pack epoch quota as non-overlapping budget packing; the
        # candidate head changes across epochs instead of growing to 3 packs.
        assert len(packs) == 2
        assert len({pack[0] for pack in packs}) == 2
        seen_heads.update(pack[0] for pack in packs)

    assert seen_heads == {0, 1, 2}


def test_length_balanced_sharding_matches_each_ddp_step_and_rank_total() -> None:
    sampler = _budget_sampler()
    sampler._world_size = 2
    sampler.distributed_pack_sharding = "length_balanced"
    costs = {0: 100, 1: 99, 2: 60, 3: 59, 4: 20, 5: 19}
    sampler._pack_frame_cost = lambda pack: costs[pack[0]]
    packs = [[index] for index in costs]

    rank_outputs = []
    reported_totals = []
    for rank in range(sampler._world_size):
        sampler._rank = rank
        rank_packs, padded, totals = sampler._shard_complete_packs(
            packs,
            [],
            random.Random(123),
        )
        assert padded == 0
        rank_outputs.append(rank_packs)
        reported_totals.append(totals)

    assert reported_totals[0] == reported_totals[1] == [179, 178]
    assert [len(rank_packs) for rank_packs in rank_outputs] == [3, 3]
    assert abs(
        sum(costs[pack[0]] for pack in rank_outputs[0])
        - sum(costs[pack[0]] for pack in rank_outputs[1])
    ) == 1
    for step_packs in zip(*rank_outputs):
        step_costs = [costs[pack[0]] for pack in step_packs]
        assert max(step_costs) - min(step_costs) == 1


def test_length_balanced_sharding_pads_whole_low_cost_pack() -> None:
    sampler = _budget_sampler()
    sampler._world_size = 3
    sampler.distributed_pack_sharding = "length_balanced"
    costs = {0: 30, 1: 20, 2: 10, 3: 5}
    sampler._pack_frame_cost = lambda pack: costs[pack[0]]
    packs = [[index] for index in costs]

    all_rank_packs = []
    for rank in range(sampler._world_size):
        sampler._rank = rank
        rank_packs, padded, _ = sampler._shard_complete_packs(
            packs,
            [],
            random.Random(321),
        )
        assert padded == 2
        assert len(rank_packs) == 2
        all_rank_packs.extend(rank_packs)

    occurrences = [pack[0] for pack in all_rank_packs]
    assert occurrences.count(3) == 2
    assert occurrences.count(2) == 2
    assert occurrences.count(0) == occurrences.count(1) == 1


def test_pack_is_action_mirrors_camera_gate() -> None:
    sampler = _sampler()
    sampler.action_num_views = 3
    # Fixture episodes all have 2 cameras -> video-only under a 3-view gate.
    assert sampler._pack_is_action([0, 2]) is False
    sampler._context.episodes[0].cam_mapping = {
        "faceImg": "face", "leftImg": "left", "rightImg": "right",
    }
    assert sampler._pack_is_action([0]) is True
    # 0 disables the gate: everything counts as action (processor parity).
    sampler.action_num_views = 0
    assert sampler._pack_is_action([2]) is True


def test_video_only_source_never_packs_with_action_events() -> None:
    """A source with ``processors.action: null`` is video-only even when its
    camera layout is identical to action data; the sampler must keep it in
    its own packs and classify them as video."""
    from x2robot_dataset_v2.samplers.data_source import DataSource

    sampler = _sampler(drop_last=False)
    sampler.action_num_views = 3
    three_cams = {"faceImg": "face", "leftImg": "left", "rightImg": "right"}
    for idx in range(5):
        sampler._context.episodes[idx].cam_mapping = dict(three_cams)

    action_src = DataSource("action_src", frame_index=None)
    video_src = DataSource("video_src", frame_index=None, action=None)
    assert video_src.processor_disabled("action") is True
    assert action_src.processor_disabled("action") is False
    owners = {0: action_src, 1: action_src, 2: video_src, 3: video_src, 4: action_src}
    sampler._context.get_source = lambda idx: owners[idx]

    assert sampler._event_is_action(0) is True
    assert sampler._event_is_action(2) is False

    packs = sampler._build_throughput_packs([0, 1, 2, 3, 4])
    for pack in packs:
        classes = {owners[idx] is video_src for idx in pack}
        assert len(classes) == 1, pack
        assert sampler._pack_is_action(pack) is (owners[pack[0]] is action_src)
    assert sorted(len(pack) for pack in packs) == [1, 2, 2]


def _class_of(pack):
    return "video" if pack[0] >= 100 else "action"


@pytest.mark.parametrize("mode", ["round_robin", "length_balanced"])
def test_video_packs_land_on_rank_aligned_steps(mode) -> None:
    sampler = _budget_sampler()
    sampler._world_size = 2
    sampler.distributed_pack_sharding = mode
    sampler._pack_frame_cost = lambda pack: 10 + pack[0] % 7
    action_packs = [[i] for i in range(5)]
    video_packs = [[100], [101], [102]]  # odd count -> one padded video pack

    rank_outputs = []
    for rank in range(2):
        sampler._rank = rank
        rank_packs, padded, _ = sampler._shard_complete_packs(
            action_packs, list(video_packs), random.Random(99)
        )
        # action 5 -> pad 1; video 3 -> pad 1
        assert padded == 2
        rank_outputs.append(rank_packs)

    assert len(rank_outputs[0]) == len(rank_outputs[1]) == 5
    for step_idx, (pack0, pack1) in enumerate(zip(*rank_outputs)):
        assert _class_of(pack0) == _class_of(pack1), (
            f"step {step_idx} class mismatch: rank0={pack0} rank1={pack1} "
            "(a lone rank skipping the action branch desyncs FSDP)"
        )
    # Both classes actually appear.
    classes = {_class_of(pack) for pack in rank_outputs[0]}
    assert classes == {"action", "video"}


def test_all_action_packs_keep_existing_behavior() -> None:
    sampler = _budget_sampler()
    sampler._world_size = 2
    sampler.distributed_pack_sharding = "length_balanced"
    sampler._pack_frame_cost = lambda pack: 10 + pack[0]
    action_packs = [[i] for i in range(4)]

    sampler._rank = 0
    rank_packs, padded, totals = sampler._shard_complete_packs(
        action_packs, [], random.Random(5)
    )
    assert padded == 0
    assert len(rank_packs) == 2
    assert len(totals) == 2
