from unittest.mock import patch

import pytest
import torch

from wall_x.model.vap.runtime.loss import (
    ARStage,
    build_action_soar_batch,
    build_ar_flow_batch,
    build_independent_flow_batch,
    build_parallel_teacher_forcing_flow_batch,
    corrupt_clean_action_prefix,
    flow_mse,
    flow_mse_per_sample,
    sample_shifted_sigma,
    step_shifted_sigma_toward_clean,
)
from wall_x.model.vap.runtime.rope import (
    HIERARCHICAL_ROPE_AXES_DIM,
    action_position_ids,
    apply_rope_4d,
    build_rope_4d_cache,
    rope_cos_sin_4d,
    text_position_ids,
)


def test_zero_position_rope_is_identity():
    q = torch.randn(2, 5, 2, 8)
    k = torch.randn_like(q)
    positions = torch.zeros(2, 5, 4, dtype=torch.long)
    rotated_q, rotated_k = apply_rope_4d(q, k, positions, axes_dim=(2, 2, 2, 2))
    assert torch.equal(rotated_q, q)
    assert torch.equal(rotated_k, k)


def test_rope_axes_rotate_only_their_own_channel_subspace():
    q = torch.ones(1, 1, 1, 8)
    k = q.clone()
    position_ids = torch.tensor([[[1, 0, 0, 0]]])
    rotated_q, _ = apply_rope_4d(q, k, position_ids, axes_dim=(2, 2, 2, 2))

    assert not torch.equal(rotated_q[..., :2], q[..., :2])
    assert torch.equal(rotated_q[..., 2:], q[..., 2:])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_rope_is_numerically_identical_to_uncached_rope(dtype):
    torch.manual_seed(11)
    q = torch.randn(2, 5, 3, 8, dtype=dtype)
    k = torch.randn_like(q)
    positions = torch.tensor(
        [
            [[0, 1, 0, 0], [0, 2, 0, 1], [4, 1, 1, 0], [4, 2, 1, 1], [8, 1, 2, 2]],
            [[0, 3, 0, 0], [0, 4, 0, 1], [4, 3, 1, 0], [4, 4, 1, 1], [8, 2, 2, 2]],
        ],
        dtype=torch.float32,
    )
    expected_q, expected_k = apply_rope_4d(q, k, positions, axes_dim=(2, 2, 2, 2))
    phase = build_rope_4d_cache(
        positions,
        head_dim=8,
        axes_dim=(2, 2, 2, 2),
        dtype=dtype,
    )
    actual_q, actual_k = apply_rope_4d(
        q,
        k,
        None,
        axes_dim=(2, 2, 2, 2),
        phase_cache=phase,
    )
    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_k, expected_k)


def test_cached_rope_builds_trig_phase_once_and_reuses_zero_copy_slice():
    q = torch.randn(1, 6, 2, 8)
    k = torch.randn_like(q)
    positions = action_position_ids(1, 2, 3)
    with patch(
        "wall_x.model.vap.runtime.rope.rope_cos_sin_4d",
        wraps=rope_cos_sin_4d,
    ) as phase_builder:
        phase = build_rope_4d_cache(
            positions,
            head_dim=8,
            axes_dim=(2, 2, 2, 2),
            dtype=q.dtype,
        )
        for _ in range(5):
            apply_rope_4d(
                q,
                k,
                None,
                axes_dim=(2, 2, 2, 2),
                phase_cache=phase,
            )
    assert phase_builder.call_count == 1

    active = phase.token_slice(3, 6)
    assert (
        active.cos.untyped_storage().data_ptr()
        == phase.cos.untyped_storage().data_ptr()
    )
    assert (
        active.sin.untyped_storage().data_ptr()
        == phase.sin.untyped_storage().data_ptr()
    )
    assert active.cos.shape == (1, 3, 4)


def test_cached_rope_rejects_incompatible_shape_dtype_and_axes():
    positions = action_position_ids(1, 2, 3)
    phase = build_rope_4d_cache(
        positions,
        head_dim=8,
        axes_dim=(2, 2, 2, 2),
        dtype=torch.float32,
    )
    incompatible_phase = build_rope_4d_cache(
        positions,
        head_dim=8,
        axes_dim=(2, 2, 2, 2),
        dtype=torch.float16,
    )
    q = torch.randn(1, 6, 2, 8)
    with pytest.raises(ValueError, match="batch/sequence"):
        apply_rope_4d(
            q[:, :5],
            q[:, :5],
            None,
            axes_dim=(2, 2, 2, 2),
            phase_cache=phase,
        )
    with pytest.raises(ValueError, match="q/k dtype"):
        apply_rope_4d(
            q.bfloat16(),
            q.bfloat16(),
            None,
            axes_dim=(2, 2, 2, 2),
            phase_cache=incompatible_phase,
        )
    with pytest.raises(ValueError, match="axis"):
        apply_rope_4d(
            q,
            q,
            None,
            axes_dim=(4, 2, 0, 2),
            phase_cache=phase,
        )


def test_hierarchical_axes_preserve_wan_spatial_budget():
    assert HIERARCHICAL_ROPE_AXES_DIM == (8, 36, 42, 42)
    assert sum(HIERARCHICAL_ROPE_AXES_DIM[:2]) == 44
    assert HIERARCHICAL_ROPE_AXES_DIM[2:] == (42, 42)


def test_action_uses_window_chunk_start_and_local_time_only():
    positions = action_position_ids(1, 2, 40, chunk_stride=40)[0]
    assert positions[0].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert positions[39].tolist() == [0.0, 40.0, 0.0, 0.0]
    assert positions[40].tolist() == [40.0, 1.0, 0.0, 0.0]
    assert positions[79].tolist() == [40.0, 40.0, 0.0, 0.0]


def test_single_global_instruction_is_anchored_at_each_window_origin():
    positions = text_position_ids(2, 4)
    assert positions[0].tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0],
        [0.0, 2.0, 2.0, 2.0],
        [0.0, 3.0, 3.0, 3.0],
    ]


def test_video_and_action_use_independent_flow_sigmas():
    clean_video = torch.ones(2, 4, 3)
    clean_action = torch.ones(2, 6, 2)
    batch = build_independent_flow_batch(
        clean_video,
        clean_action,
        video_sigma=torch.zeros(2),
        action_sigma=torch.ones(2),
        video_noise=torch.zeros_like(clean_video),
        action_noise=torch.zeros_like(clean_action),
    )
    assert torch.equal(batch.noisy_video, clean_video)
    assert torch.equal(batch.noisy_action, torch.zeros_like(clean_action))
    assert flow_mse(batch.video_target, batch.video_target).item() == 0.0


def test_video_boundary_is_kept_clean_and_excluded_from_loss():
    clean_video = torch.ones(1, 2, 2)
    clean_action = torch.ones(1, 2, 1)
    condition = torch.tensor([[[True], [False]]])
    batch = build_independent_flow_batch(
        clean_video,
        clean_action,
        video_sigma=torch.ones(1),
        action_sigma=torch.ones(1),
        video_noise=torch.zeros_like(clean_video),
        action_noise=torch.zeros_like(clean_action),
        video_condition_mask=condition,
    )
    assert torch.equal(batch.noisy_video[:, :1], clean_video[:, :1])
    assert torch.equal(batch.noisy_video[:, 1:], torch.zeros(1, 1, 2))
    assert not batch.video_loss_mask[:, :1].any()
    assert batch.video_loss_mask[:, 1:].all()


def test_ar_flow_uses_clean_prefix_active_sigma_and_noise_suffix():
    clean_video = torch.ones(4, 1, 1, 5, 1, 1)
    clean_action = torch.ones(4, 4, 1)
    stages = torch.tensor(
        [ARStage.A0, ARStage.V0, ARStage.A1, ARStage.V1], dtype=torch.long
    )
    flow = build_ar_flow_batch(
        clean_video,
        clean_action,
        num_chunks=2,
        future_video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        stage_ids=stages,
        video_sigma=torch.full((4,), 0.5),
        action_sigma=torch.full((4,), 0.5),
        video_noise=torch.zeros_like(clean_video),
        action_noise=torch.zeros_like(clean_action),
    )

    assert torch.equal(
        flow.video_chunk_sigma,
        torch.tensor([[1.0, 1.0], [0.5, 1.0], [0.0, 1.0], [0.0, 0.5]]),
    )
    assert torch.equal(
        flow.action_chunk_sigma,
        torch.tensor([[0.5, 1.0], [0.0, 1.0], [0.0, 0.5], [0.0, 0.0]]),
    )
    assert torch.equal(flow.noisy_video[:, :, :, 0], clean_video[:, :, :, 0])
    assert flow.video_loss_mask.flatten(1).sum(dim=1).tolist() == [0, 2, 0, 2]
    assert flow.action_loss_mask.flatten(1).sum(dim=1).tolist() == [2, 0, 2, 0]
    assert torch.equal(flow.noisy_action[2, :2], clean_action[2, :2])
    assert torch.equal(flow.noisy_action[2, 2:], torch.full((2, 1), 0.5))
    assert torch.equal(flow.noisy_video[3, :, :, 1:3], clean_video[3, :, :, 1:3])
    assert torch.equal(flow.noisy_video[3, :, :, 3:], torch.full((1, 1, 2, 1, 1), 0.5))


def test_flow_mse_per_sample_keeps_inactive_stage_zero():
    prediction = torch.tensor([[[1.0], [3.0]], [[5.0], [7.0]]])
    target = torch.zeros_like(prediction)
    mask = torch.tensor([[[True], [False]], [[False], [False]]])
    result = flow_mse_per_sample(prediction, target, mask=mask)
    assert result.tolist() == [1.0, 0.0]


def test_flow_mse_per_sample_normalizes_dimension_weights():
    prediction = torch.tensor([[[1.0, 2.0, 3.0]]])
    target = torch.zeros_like(prediction)
    mask = torch.ones_like(prediction, dtype=torch.bool)
    weights = torch.tensor([[[2.0, 1.0, 1.0]]])
    result = flow_mse_per_sample(
        prediction,
        target,
        mask=mask,
        element_weights=weights,
    )
    assert result.tolist() == [3.75]

    unnormalized = flow_mse_per_sample(
        prediction,
        target,
        mask=mask,
        element_weights=weights,
        element_weight_normalization="valid_mean",
    )
    assert unnormalized.tolist() == [5.0]

    # The denominator follows the valid weighted elements, not the raw tensor
    # width, so masking a dimension cannot dilute a sample's loss.
    mask[..., 2] = False
    result = flow_mse_per_sample(
        prediction,
        target,
        mask=mask,
        element_weights=weights,
    )
    assert result.tolist() == [2.0]


def test_parallel_teacher_forcing_uses_independent_action_chunk_sigmas():
    clean_video = torch.ones(1, 1, 1, 5, 1, 1)
    clean_action = torch.ones(1, 4, 1)
    flow = build_parallel_teacher_forcing_flow_batch(
        clean_video,
        clean_action,
        num_chunks=2,
        future_video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        video_chunk_sigma=torch.tensor([[0.25, 0.75]]),
        action_sigma=torch.tensor([[0.25, 0.75]]),
        video_noise=torch.zeros_like(clean_video),
        action_noise=torch.zeros_like(clean_action),
    )
    assert torch.equal(
        flow.noisy_video.flatten(), torch.tensor([1.0, 0.75, 0.75, 0.25, 0.25])
    )
    assert torch.equal(
        flow.noisy_action.flatten(), torch.tensor([0.75, 0.75, 0.25, 0.25])
    )
    assert torch.equal(flow.action_sigma, torch.tensor([[0.25, 0.75]]))
    assert not flow.video_loss_mask[:, :, :, :1].any()
    assert flow.video_loss_mask[:, :, :, 1:].all()
    assert flow.action_loss_mask.all()


def test_action_prefix_corruption_only_changes_valid_non_gripper_a0_values():
    clean_action = torch.zeros(4, 8, 20)
    clean_action[0, 0, 0] = 0.995
    dof_mask = torch.ones_like(clean_action, dtype=torch.bool)
    dof_mask[:, 1, 3] = False

    result = corrupt_clean_action_prefix(
        clean_action,
        dof_mask,
        action_steps_per_chunk=4,
        probability=1.0,
        std=0.02,
        exclude_dims=(9, 19),
        generator=torch.Generator().manual_seed(17),
    )

    assert result.sample_fraction.item() == 1.0
    assert 0.0 < result.rms.item() <= 0.03
    assert torch.equal(result.actions[:, 4:], clean_action[:, 4:])
    assert torch.equal(result.actions[:, :4, 9], clean_action[:, :4, 9])
    assert torch.equal(result.actions[:, :4, 19], clean_action[:, :4, 19])
    assert result.actions[:, 1, 3].equal(clean_action[:, 1, 3])
    assert not torch.equal(result.actions[:, :4, 0], clean_action[:, :4, 0])
    assert result.actions.min().item() >= -1.0
    assert result.actions.max().item() <= 1.0


def test_action_prefix_corruption_supports_per_example_std_choices():
    clean_action = torch.zeros(12, 8, 4)
    result = corrupt_clean_action_prefix(
        clean_action,
        torch.ones_like(clean_action, dtype=torch.bool),
        action_steps_per_chunk=4,
        probability=1.0,
        std=0.02,
        std_choices=(0.01, 0.02, 0.03),
        generator=torch.Generator().manual_seed(9),
    )
    assert result.sample_fraction.item() == 1.0
    assert result.actions.shape == clean_action.shape
    assert result.actions[:, 4:].equal(clean_action[:, 4:])


def test_disabled_action_prefix_corruption_is_an_exact_noop():
    clean_action = torch.randn(2, 8, 4)
    result = corrupt_clean_action_prefix(
        clean_action,
        torch.ones_like(clean_action, dtype=torch.bool),
        action_steps_per_chunk=4,
        probability=0.0,
        std=0.02,
    )

    assert result.actions is clean_action
    assert result.sample_fraction.item() == 0.0
    assert result.rms.item() == 0.0


def test_action_soar_uses_one_deployed_step_and_preserves_clean_endpoint():
    clean = torch.tensor([[[0.2], [0.4], [-0.2], [-0.4]]])
    noise = torch.tensor([[[1.0], [0.5], [-1.0], [-0.5]]])
    sigma = torch.tensor([[0.75, 0.50]])
    scale = sigma.repeat_interleave(2, dim=1)[..., None]
    noisy = (1.0 - scale) * clean + scale * noise
    velocity = (noise - clean).requires_grad_()

    result = build_action_soar_batch(
        clean,
        noisy,
        noise,
        velocity,
        action_sigma=sigma,
        action_steps_per_chunk=2,
        shift=1.0,
        inference_steps=8,
        min_aux_sigma=0.05,
        generator=torch.Generator().manual_seed(7),
    )

    assert torch.allclose(result.next_sigma, torch.tensor([[0.625, 0.375]]))
    aux_scale = result.aux_sigma.repeat_interleave(2, dim=1)[..., None]
    recovered = result.noisy_action.float() - aux_scale * result.correction_target
    assert torch.allclose(recovered, clean.float(), atol=1e-6)
    assert result.rollout_rms.item() < 1e-6
    assert not result.noisy_action.requires_grad


def test_shifted_action_soar_step_is_taken_in_unshifted_time():
    base = torch.tensor([0.8])
    shift = 2.0
    sigma = shift * base / (1.0 + (shift - 1.0) * base)
    next_sigma = step_shifted_sigma_toward_clean(
        sigma,
        shift=shift,
        inference_steps=8,
    )
    expected_base = base - 1.0 / 8.0
    expected = shift * expected_base / (1.0 + (shift - 1.0) * expected_base)
    assert torch.allclose(next_sigma, expected)


def test_logit_normal_sigma_matches_seeded_sigmoid_normal_then_shift():
    expected_generator = torch.Generator().manual_seed(1234)
    base = torch.sigmoid(
        torch.randn(64, generator=expected_generator) * 0.75 - 0.25
    )
    expected = 2.0 * base / (1.0 + base)

    actual_generator = torch.Generator().manual_seed(1234)
    actual = sample_shifted_sigma(
        64,
        shift=2.0,
        device="cpu",
        generator=actual_generator,
        sample_mode="logit_normal",
        logit_mean=-0.25,
        logit_std=0.75,
    )

    assert torch.equal(actual, expected)
    assert torch.all((actual > 0.0) & (actual < 1.0))


def test_sigma_sampler_rejects_invalid_logit_normal_contract():
    with pytest.raises(ValueError, match="logit_std"):
        sample_shifted_sigma(
            4,
            shift=1.0,
            device="cpu",
            sample_mode="logit_normal",
            logit_std=0.0,
        )
    with pytest.raises(ValueError, match="sample_mode"):
        sample_shifted_sigma(
            4,
            shift=1.0,
            device="cpu",
            sample_mode="power_law",
        )
