import pytest
import torch

from wall_x.model.vap.runtime.layout import (
    ActionStageLayout,
    InterleaveLayout,
    ParallelTeacherForcingLayout,
    VideoOnlyParallelTeacherForcingLayout,
)
from wall_x.model.vap.runtime.rope import action_position_ids


def test_ivava_layout_and_mask_are_exact():
    layout = InterleaveLayout(
        num_chunks=2,
        condition_video_tokens=2,
        video_tokens_per_chunk=2,
        action_tokens_per_chunk=1,
    )
    # Physical [I,I,V0,V0,V1,V1,A0,A1] -> logical I,A0,V0,A1,V1.
    assert layout.logical_to_physical().tolist() == [0, 1, 6, 2, 3, 7, 4, 5]
    assert layout.logical_ranks().tolist() == [0, 0, 1, 2, 2, 3, 4, 4]
    ranks = layout.logical_ranks()
    expected = ranks[:, None] >= ranks[None, :]
    assert torch.equal(layout.attention_mask(), expected)


def test_pack_unpack_roundtrip():
    layout = InterleaveLayout(2, 1, 2, 3)
    video = torch.arange(5).reshape(1, 5, 1)
    action = torch.arange(100, 106).reshape(1, 6, 1)
    restored_video, restored_action = layout.unpack(layout.pack(video, action))
    assert torch.equal(restored_video, video)
    assert torch.equal(restored_action, action)


def test_action_stage_layout_contains_only_exact_causal_prefix():
    a0 = ActionStageLayout(2, 0, 2, 3, 2)
    # Physical [I,I,A0,A0] is already logical I,A0.
    assert a0.num_video_tokens == 2
    assert a0.num_action_tokens == 2
    assert a0.logical_to_physical().tolist() == [0, 1, 2, 3]
    assert a0.logical_ranks().tolist() == [0, 0, 1, 1]

    a1 = ActionStageLayout(2, 1, 2, 3, 2)
    # Physical [I,I,V0,V0,V0,A0,A0,A1,A1] -> I,A0,V0,A1.
    assert a1.num_video_tokens == 5
    assert a1.num_action_tokens == 4
    assert a1.logical_to_physical().tolist() == [0, 1, 5, 6, 2, 3, 4, 7, 8]
    assert a1.logical_ranks().tolist() == [0, 0, 1, 1, 2, 2, 2, 3, 3]
    expected = a1.logical_ranks()[:, None] >= a1.logical_ranks()[None, :]
    assert torch.equal(a1.attention_mask(), expected)


def test_parallel_teacher_forcing_layout_is_exact_and_omits_final_clean_video():
    layout = ParallelTeacherForcingLayout(2, 1, 2, 1)
    # Physical video [I,V0c,V0n,V1n], action [A0c,A0n,A1c,A1n].
    assert layout.num_video_tokens == 7
    assert layout.num_action_tokens == 4
    assert layout.logical_to_physical().tolist() == [0, 7, 8, 1, 2, 3, 4, 9, 10, 5, 6]
    assert layout.logical_roles().tolist() == [0, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2]
    assert layout.logical_stages().tolist() == [-1, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3]

    mask = layout.attention_mask()
    # A0 noisy sees I and its own noisy block, never the same-stage clean target.
    assert mask[2].nonzero().flatten().tolist() == [0, 2]
    # V0 noisy sees I, clean A0 and its own two-token noisy block.
    assert mask[5].nonzero().flatten().tolist() == [0, 1, 5, 6]
    # A1 noisy sees clean A0/V0, but no earlier noisy copy or clean A1.
    assert mask[8].nonzero().flatten().tolist() == [0, 1, 3, 4, 8]
    # V1 noisy consumes all clean prefix stages and itself.
    assert mask[9].nonzero().flatten().tolist() == [0, 1, 3, 4, 7, 9, 10]


def test_parallel_teacher_forcing_expand_select_and_roundtrip():
    layout = ParallelTeacherForcingLayout(2, 1, 2, 1)
    clean_video = torch.tensor([[[0], [10], [11], [20], [21]]])
    noisy_video = torch.tensor([[[0], [110], [111], [120], [121]]])
    clean_action = torch.tensor([[[30], [40]]])
    noisy_action = torch.tensor([[[130], [140]]])
    video = layout.expand_video(clean_video, noisy_video)
    action = layout.expand_action(clean_action, noisy_action)
    assert video.flatten().tolist() == [0, 10, 11, 110, 111, 120, 121]
    assert action.flatten().tolist() == [30, 130, 40, 140]
    assert layout.noisy_video(video).flatten().tolist() == [110, 111, 120, 121]
    assert layout.noisy_action(action).flatten().tolist() == [130, 140]
    restored_video, restored_action = layout.unpack(layout.pack(video, action))
    assert torch.equal(restored_video, video)
    assert torch.equal(restored_action, action)


def test_robust_a0_layout_isolates_corruption_to_noisy_a1():
    layout = ParallelTeacherForcingLayout(2, 1, 2, 1, robust_a0=True)
    # Physical video [I,V0c,V0n,V1n], Action [A0c,A0r,A0n,A1c,A1n].
    assert layout.num_video_tokens == 7
    assert layout.num_action_tokens == 5
    assert layout.logical_to_physical().tolist() == [
        0,
        7,
        8,
        9,
        1,
        2,
        3,
        4,
        10,
        11,
        5,
        6,
    ]
    assert layout.logical_roles().tolist() == [0, 1, 3, 2, 1, 1, 2, 2, 1, 2, 2, 2]
    assert layout.logical_stages().tolist() == [-1, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3]

    mask = layout.attention_mask()
    # The robust copy is an isolated I-conditioned history representation.
    assert mask[2].nonzero().flatten().tolist() == [0, 2]
    # V0 noisy still sees clean A0, never robust A0.
    assert mask[6].nonzero().flatten().tolist() == [0, 1, 6, 7]
    # Clean A1 retains the physical clean chain used later by V1.
    assert mask[8].nonzero().flatten().tolist() == [0, 1, 4, 5, 8]
    # Only noisy A1 swaps clean A0 for robust A0.
    assert mask[9].nonzero().flatten().tolist() == [0, 2, 4, 5, 9]
    # V1 sees clean A0/V0/A1 and never the corrupted duplicate.
    assert mask[10].nonzero().flatten().tolist() == [0, 1, 4, 5, 8, 10, 11]

    clean = torch.tensor([[[30], [40]]])
    noisy = torch.tensor([[[130], [140]]])
    robust = torch.tensor([[[31]]])
    expanded = layout.expand_action(clean, noisy, robust_a0=robust)
    assert expanded.flatten().tolist() == [30, 31, 130, 40, 140]
    assert layout.noisy_action(expanded).flatten().tolist() == [130, 140]

    # A0_clean/A0_robust/A0_noisy represent the same physical trajectory
    # coordinates. The duplicate must not create a new 4D MRoPE event.
    base_positions = action_position_ids(1, 2, 1, chunk_stride=1)
    expanded_positions = layout.expand_action(base_positions, base_positions)
    assert torch.equal(expanded_positions[:, 0], expanded_positions[:, 1])
    assert torch.equal(expanded_positions[:, 1], expanded_positions[:, 2])
    assert not torch.equal(expanded_positions[:, 2], expanded_positions[:, 3])


def test_robust_a0_rejects_non_ivava_layouts_and_bad_values():
    with pytest.raises(ValueError, match="two-chunk"):
        ParallelTeacherForcingLayout(3, 1, 2, 1, robust_a0=True)

    layout = ParallelTeacherForcingLayout(2, 1, 2, 1, robust_a0=True)
    clean = torch.zeros(1, 2, 1)
    noisy = torch.zeros_like(clean)
    with pytest.raises(ValueError, match="one clean Action chunk"):
        layout.expand_action(clean, noisy, robust_a0=torch.zeros(1, 2, 1))


def test_video_only_layout_never_exposes_dummy_action_to_video_queries():
    layout = VideoOnlyParallelTeacherForcingLayout(2, 1, 2, 1)
    mask = layout.attention_mask()
    modalities = layout.logical_modalities()
    video_queries = (modalities == layout.VIDEO).nonzero().flatten()
    action_keys = (modalities == layout.ACTION).nonzero().flatten()
    assert not mask[video_queries[:, None], action_keys[None, :]].any()

    # Logical sequence: I,A0c,A0n,V0c,V0n,A1c,A1n,V1n.
    # V0 noisy sees only I and its own noisy video block.
    assert mask[5].nonzero().flatten().tolist() == [0, 5, 6]
    # V1 noisy sees I + clean V0 + its own noisy block, but no dummy actions.
    assert mask[9].nonzero().flatten().tolist() == [0, 3, 4, 9, 10]


def test_four_chunk_video_only_layout_is_strictly_causal():
    layout = VideoOnlyParallelTeacherForcingLayout(4, 1, 2, 1)
    mask = layout.attention_mask()
    modalities = layout.logical_modalities()
    roles = layout.logical_roles()
    stages = layout.logical_stages()

    video_queries = (modalities == layout.VIDEO).nonzero().flatten()
    action_keys = (modalities == layout.ACTION).nonzero().flatten()
    assert not mask[video_queries[:, None], action_keys[None, :]].any()

    for chunk in range(4):
        stage = 2 * chunk + 1
        noisy_queries = (
            ((modalities == layout.VIDEO) & (roles == layout.NOISY) & (stages == stage))
            .nonzero()
            .flatten()
        )
        visible = mask[noisy_queries[0]]
        # Each Vj target sees every earlier clean Video stage and its own noisy
        # block, but neither clean(Vj) nor any future/noisy sibling stage.
        expected = (
            (roles == layout.CONDITION)
            | (
                (modalities == layout.VIDEO)
                & (roles == layout.CLEAN)
                & (stages < stage)
            )
            | (
                (modalities == layout.VIDEO)
                & (roles == layout.NOISY)
                & (stages == stage)
            )
        )
        assert torch.equal(visible, expected)


def test_paired_layout_mask_is_unchanged_by_video_only_layout_addition():
    layout = ParallelTeacherForcingLayout(2, 1, 2, 1)
    # V1 still consumes clean A0/V0/A1 on the paired path.
    assert layout.attention_mask()[9].nonzero().flatten().tolist() == [
        0,
        1,
        3,
        4,
        7,
        9,
        10,
    ]
