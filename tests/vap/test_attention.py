import copy

import torch

from wall_x.model.vap.runtime.attention import VAPJointAttention
from wall_x.model.vap.runtime.layout import InterleaveLayout, ParallelTeacherForcingLayout
from wall_x.model.vap.runtime.rope import action_position_ids


def test_joint_attention_forward_shape():
    layout = InterleaveLayout(2, 1, 2, 3)
    attention = VAPJointAttention(
        video_dim=8,
        action_dim=6,
        num_heads=2,
        head_dim=8,
        rope_axes_dim=(2, 2, 2, 2),
    )
    video = torch.randn(2, 5, 8)
    action = torch.randn(2, 6, 6)
    video_positions = torch.zeros(2, 5, 4, dtype=torch.long)
    action_positions = action_position_ids(2, 2, 3)
    video_out, action_out = attention(
        video,
        action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    assert video_out.shape == video.shape
    assert action_out.shape == action.shape


def test_ivava_action_causality_is_exact():
    torch.manual_seed(7)
    layout = InterleaveLayout(2, 1, 2, 3)
    attention = VAPJointAttention(
        video_dim=8,
        action_dim=6,
        num_heads=2,
        head_dim=8,
        rope_axes_dim=(2, 2, 2, 2),
    ).eval()
    video = torch.randn(1, 5, 8)
    action = torch.randn(1, 6, 6)
    video_positions = torch.zeros(1, 5, 4, dtype=torch.long)
    action_positions = action_position_ids(1, 2, 3)
    baseline_v, baseline_a = attention(
        video,
        action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    changed_v0 = video.clone()
    changed_v0[:, 1:3] += 100
    v0_v, v0_a = attention(
        changed_v0,
        action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    # A0 is before V0 and therefore cannot see future video.
    assert torch.allclose(v0_a[:, :3], baseline_a[:, :3])
    assert not torch.allclose(v0_a[:, 3:], baseline_a[:, 3:])

    changed_v1 = video.clone()
    changed_v1[:, 3:] += 100
    v1_v, v1_a = attention(
        changed_v1,
        action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    # A1 is before V1 and cannot see it.
    assert torch.allclose(v1_a, baseline_a)
    assert not torch.allclose(v1_v[:, 3:], baseline_v[:, 3:])

    changed_a0 = action.clone()
    changed_a0[:, :3] += 100
    a0_v, _ = attention(
        video,
        changed_a0,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    # V0 is after A0 and consumes the action plan.
    assert not torch.allclose(a0_v[:, 1:3], baseline_v[:, 1:3])


def _parallel_teacher_forcing_inputs():
    packed_layout = ParallelTeacherForcingLayout(2, 1, 2, 1)
    clean_video = torch.randn(1, 5, 8)
    noisy_video = torch.randn(1, 5, 8)
    noisy_video[:, :1] = clean_video[:, :1]
    clean_action = torch.randn(1, 2, 6)
    noisy_action = torch.randn(1, 2, 6)
    base_video_positions = torch.zeros(1, 5, 4, dtype=torch.long)
    base_action_positions = action_position_ids(1, 2, 1)
    return (
        packed_layout,
        clean_video,
        noisy_video,
        clean_action,
        noisy_action,
        packed_layout.expand_video(clean_video, noisy_video),
        packed_layout.expand_action(clean_action, noisy_action),
        packed_layout.expand_video(base_video_positions, base_video_positions),
        packed_layout.expand_action(base_action_positions, base_action_positions),
    )


def test_robust_a0_attention_changes_only_robust_copy_and_noisy_a1():
    torch.manual_seed(17)
    layout = ParallelTeacherForcingLayout(2, 1, 2, 1, robust_a0=True)
    attention = VAPJointAttention(
        video_dim=8,
        action_dim=6,
        num_heads=2,
        head_dim=8,
        rope_axes_dim=(2, 2, 2, 2),
    ).eval()
    clean_video = torch.randn(1, 5, 8)
    noisy_video = torch.randn(1, 5, 8)
    noisy_video[:, :1] = clean_video[:, :1]
    clean_action = torch.randn(1, 2, 6)
    noisy_action = torch.randn(1, 2, 6)
    robust_a0 = clean_action[:, :1].clone()
    video = layout.expand_video(clean_video, noisy_video)
    action = layout.expand_action(clean_action, noisy_action, robust_a0=robust_a0)
    video_positions = layout.expand_video(
        torch.zeros(1, 5, 4, dtype=torch.long),
        torch.zeros(1, 5, 4, dtype=torch.long),
    )
    base_action_positions = action_position_ids(1, 2, 1)
    action_positions = layout.expand_action(
        base_action_positions, base_action_positions
    )

    baseline_v, baseline_a = attention(
        video,
        action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    changed_action = action.clone()
    changed_action[:, 1] += 10.0  # physical A0_robust only
    changed_v, changed_a = attention(
        video,
        changed_action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )

    # No Video target consumes A0_robust, including V1.
    assert torch.allclose(changed_v, baseline_v)
    # A0 clean/noisy and clean A1 keep the historical clean chain.
    assert torch.allclose(changed_a[:, [0, 2, 3]], baseline_a[:, [0, 2, 3]])
    # The robust token itself and noisy A1 are the only affected Action outputs.
    assert not torch.allclose(changed_a[:, 1], baseline_a[:, 1])
    assert not torch.allclose(changed_a[:, 4], baseline_a[:, 4])


def _serial_stage_loss(attention, clean_video, noisy_video, clean_action, noisy_action):
    layout = InterleaveLayout(2, 1, 2, 1)
    video_positions = torch.zeros(1, 5, 4, dtype=torch.long)
    action_positions = action_position_ids(1, 2, 1)
    losses = []
    # A0: only I is clean; every future block can contain arbitrary suffix noise.
    v, a = attention(
        torch.cat((clean_video[:, :1], noisy_video[:, 1:]), dim=1),
        noisy_action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    losses.append(a[:, :1].square().sum())
    # V0: clean A0 is the only generated prefix stage.
    v, a = attention(
        torch.cat((clean_video[:, :1], noisy_video[:, 1:]), dim=1),
        torch.cat((clean_action[:, :1], noisy_action[:, 1:]), dim=1),
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    losses.append(v[:, 1:3].square().sum())
    # A1: I,A0,V0 are clean.
    v, a = attention(
        torch.cat((clean_video[:, :3], noisy_video[:, 3:]), dim=1),
        torch.cat((clean_action[:, :1], noisy_action[:, 1:]), dim=1),
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    losses.append(a[:, 1:].square().sum())
    # V1: every preceding IVAVA stage is clean.
    v, a = attention(
        torch.cat((clean_video[:, :3], noisy_video[:, 3:]), dim=1),
        clean_action,
        video_position_ids=video_positions,
        action_position_ids=action_positions,
        layout=layout,
    )
    losses.append(v[:, 3:].square().sum())
    return torch.stack(losses)


def test_packed_teacher_forcing_matches_four_serial_stage_outputs_and_gradients():
    torch.manual_seed(19)
    packed_attention = VAPJointAttention(
        video_dim=8,
        action_dim=6,
        num_heads=2,
        head_dim=8,
        rope_axes_dim=(2, 2, 2, 2),
    ).eval()
    serial_attention = copy.deepcopy(packed_attention)
    (
        layout,
        clean_video,
        noisy_video,
        clean_action,
        noisy_action,
        packed_video,
        packed_action,
        packed_video_positions,
        packed_action_positions,
    ) = _parallel_teacher_forcing_inputs()
    packed_v, packed_a = packed_attention(
        packed_video,
        packed_action,
        video_position_ids=packed_video_positions,
        action_position_ids=packed_action_positions,
        layout=layout,
    )
    packed_losses = torch.stack(
        (
            layout.noisy_action(packed_a)[:, :1].square().sum(),
            layout.noisy_video(packed_v)[:, :2].square().sum(),
            layout.noisy_action(packed_a)[:, 1:].square().sum(),
            layout.noisy_video(packed_v)[:, 2:].square().sum(),
        )
    )
    serial_losses = _serial_stage_loss(
        serial_attention,
        clean_video,
        noisy_video,
        clean_action,
        noisy_action,
    )
    assert torch.allclose(packed_losses, serial_losses, atol=1e-5, rtol=1e-5)

    packed_losses.sum().backward()
    serial_losses.sum().backward()
    for packed_parameter, serial_parameter in zip(
        packed_attention.parameters(), serial_attention.parameters()
    ):
        assert torch.allclose(
            packed_parameter.grad,
            serial_parameter.grad,
            atol=2e-5,
            rtol=2e-5,
        )


def test_vap_materializes_independent_projections_from_packed_wan_qkv():
    from wall_x.model.vga.modeling.wan_dit import SelfAttention

    wan = SelfAttention(dim=8, num_heads=2, head_dim=4)
    attention = VAPJointAttention(
        video_dim=8,
        action_dim=4,
        num_heads=2,
        head_dim=4,
        rope_axes_dim=(2, 1, 1),
        wan_attention=wan,
    )

    projections = [attention.video_q, attention.video_k, attention.video_v]
    assert all(isinstance(projection, torch.nn.Linear) for projection in projections)
    assert len({id(projection.weight) for projection in projections}) == 3
    assert not any("._packed." in name for name, _ in attention.named_parameters())
    inputs = torch.randn(2, 3, 8)
    for name, projection in zip(("q", "k", "v"), projections):
        source = getattr(wan, name)
        torch.testing.assert_close(projection.weight, source.weight)
        torch.testing.assert_close(projection.bias, source.bias)
        torch.testing.assert_close(projection(inputs), source(inputs))
