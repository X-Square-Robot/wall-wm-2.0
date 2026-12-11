from types import SimpleNamespace

import pytest
import torch

from wall_x.model.vap.runtime.data import (
    IVAVAChunkLocalActionNormalizer,
    inspect_vga_batch,
    rebase_normalized_relative_action_chunks,
    rebase_relative_action_chunks,
    split_vga_batch,
)


def _batch(video_horizon=40, action_horizon=80):
    batch_size = 2
    obs = {
        "view0": torch.zeros(batch_size, 1, 4, 5, 3),
        "view1": torch.zeros(batch_size, 1, 4, 5, 3),
        "agent_pos": torch.zeros(batch_size, 1, 20),
    }
    frames = torch.arange(video_horizon).reshape(1, video_horizon, 1, 1, 1)
    frames = frames.expand(batch_size, -1, 4, 5, 3).float()
    next_obs = {"view0": frames, "view1": frames.clone()}
    action = torch.zeros(batch_size, action_horizon, 20)
    return {
        "obs": obs,
        "next_obs": next_obs,
        "action": action,
        "dof_mask": torch.ones_like(action),
        "instruction": ["a", "b"],
    }


def test_existing_horizons_split_into_two_without_expanding_window():
    batch = _batch()
    frames = batch["next_obs"]["view0"]
    report = inspect_vga_batch(batch)
    assert (report.future_frames, report.action_steps) == (40, 80)
    assert report.equal_view_lengths
    assert report.action_steps_per_video_frame == 2.0
    chunks = split_vga_batch(batch)
    assert chunks.video_chunks["view0"].shape == (2, 2, 20, 4, 5, 3)
    assert chunks.actions.shape == (2, 2, 40, 20)
    assert chunks.dof_mask.shape == chunks.actions.shape
    sequences = chunks.continuous_video_sequence()
    assert sequences["view0"].shape == (2, 41, 4, 5, 3)
    assert torch.equal(sequences["view0"][:, :1], batch["obs"]["view0"])
    assert torch.equal(sequences["view0"][:, 1:], frames)


def test_per_chunk_state_conditioning_is_preserved_by_batch_split():
    batch = _batch(video_horizon=4, action_horizon=4)
    batch["obs"]["agent_pos"] = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    )
    chunks = split_vga_batch(
        batch,
        num_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
    )

    assert torch.equal(
        chunks.chunk_start_states(num_chunks=2),
        batch["obs"]["agent_pos"],
    )


def test_chunk_state_condition_rejects_ambiguous_temporal_width():
    batch = _batch(video_horizon=4, action_horizon=4)
    batch["obs"]["agent_pos"] = torch.zeros(2, 3, 20)
    chunks = split_vga_batch(
        batch,
        num_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
    )

    with pytest.raises(ValueError, match="state axis"):
        chunks.chunk_start_states(num_chunks=2)


def test_action_valid_mask_is_applied_before_chunk_split():
    batch = _batch()
    validity = torch.ones(2, 80)
    validity[0, 39] = 0
    validity[1, 40:44] = 0
    batch["action_valid_mask"] = validity

    chunks = split_vga_batch(batch)

    assert chunks.dof_mask.shape == (2, 2, 40, 20)
    assert torch.count_nonzero(chunks.dof_mask[0, 0, 39]) == 0
    assert torch.count_nonzero(chunks.dof_mask[1, 1, :4]) == 0
    assert torch.all(chunks.dof_mask[0, 1] == 1)


def test_per_dof_action_valid_mask_is_supported():
    batch = _batch()
    validity = torch.ones_like(batch["action"])
    validity[0, 40, 3:7] = 0
    batch["action_valid_mask"] = validity

    chunks = split_vga_batch(batch)

    assert torch.count_nonzero(chunks.dof_mask[0, 1, 0, 3:7]) == 0
    assert torch.all(chunks.dof_mask[0, 1, 0, :3] == 1)


@pytest.mark.parametrize(
    "validity",
    [
        torch.ones(2, 79),
        torch.ones(2, 80, 1),
        torch.ones(2, 2, 40, 20),
    ],
)
def test_malformed_action_valid_mask_is_rejected(validity):
    batch = _batch()
    batch["action_valid_mask"] = validity

    with pytest.raises(ValueError, match="action_valid_mask"):
        split_vga_batch(batch)


@pytest.mark.parametrize("video_horizon,action_horizon", [(39, 80), (40, 79)])
def test_wrong_two_window_horizon_is_rejected(video_horizon, action_horizon):
    with pytest.raises(ValueError, match="horizon"):
        split_vga_batch(_batch(video_horizon, action_horizon))


def test_non_wan_compatible_chunk_is_rejected_without_padding():
    chunks = split_vga_batch(
        _batch(38, 76),
        video_frames_per_chunk=19,
        action_steps_per_chunk=38,
    )
    with pytest.raises(ValueError, match=r"4N\+1"):
        chunks.continuous_video_sequence()


def test_chunk_local_normalizer_exposes_underlying_min():
    class FakeNormalizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.min = {"robot_type": torch.zeros(1)}

    base = FakeNormalizer()
    wrapped = IVAVAChunkLocalActionNormalizer(
        base,
        {"ee_cartesian_pos_relative": 3},
        action_steps_per_chunk=40,
        num_chunks=2,
    )

    assert wrapped.min is base.min


def test_chunk_local_normalizer_delegates_list_input_unchanged():
    class FakeNormalizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.min = {"robot_type": torch.zeros(1)}
            self.last_values = None

        def normalize_data(self, values, dataset_names):
            del dataset_names
            self.last_values = values
            return values

    base = FakeNormalizer()
    wrapped = IVAVAChunkLocalActionNormalizer(
        base,
        {"ee_cartesian_pos_relative": 3},
        action_steps_per_chunk=40,
        num_chunks=2,
    )
    values = [torch.zeros(1, 3)]

    result = wrapped.normalize_data(values, ["robot_type"])

    assert result is values
    assert base.last_values is values


def test_chunk_local_normalizer_rebases_full_tensor_horizon():
    class IdentityNormalizer(torch.nn.Module):
        def normalize_data(self, values, dataset_names):
            del dataset_names
            return values

    wrapped = IVAVAChunkLocalActionNormalizer(
        IdentityNormalizer(),
        {"ee_cartesian_pos_relative": 3},
        action_steps_per_chunk=2,
        num_chunks=2,
    )
    values = torch.tensor(
        [[[0.5, 0.0, 0.0], [1.0, 0.0, 0.0],
          [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
    )

    result = wrapped.normalize_data(values, ["robot_type"])

    assert torch.equal(result[:, :2], values[:, :2])
    assert torch.equal(
        result[:, 2:],
        torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]),
    )


def test_v2_normalized_actions_are_decoded_rebased_and_encoded():
    class AffineNormalizer(torch.nn.Module):
        def normalize_data(self, values, dataset_names):
            assert dataset_names == ["robotwin_arx5"]
            return values * 2.0 + 1.0

        def unnormalize_data(self, values, dataset_names, dof_mask=None):
            assert dataset_names == ["robotwin_arx5"]
            assert dof_mask is None
            return (values - 1.0) / 2.0

    raw = torch.tensor(
        [[[0.5, 0.0, 0.0], [1.0, 0.0, 0.0],
          [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
    )
    normalizer = AffineNormalizer()
    normalized = normalizer.normalize_data(raw, ["robotwin_arx5"])

    result = rebase_normalized_relative_action_chunks(
        normalized,
        normalizer,
        ["robotwin_arx5"],
        {"ee_cartesian_pos_relative": 3},
        action_steps_per_chunk=2,
        num_chunks=2,
        dof_mask=torch.ones_like(normalized),
    )

    expected_raw = raw.clone()
    expected_raw[:, 2:] -= raw[:, 1:2]
    assert torch.equal(
        result,
        normalizer.normalize_data(expected_raw, ["robotwin_arx5"]),
    )


def test_rebase_keeps_canonical_width_when_internal_dofs_are_masked():
    from wall_x.model.core.action.normalizer import Normalizer

    dof = {
        "follow_left_ee_cartesian_pos_relative": 3,
        "follow_left_ee_rotation_6D_relative": 6,
        "follow_left_gripper": 1,
        "follow_right_ee_cartesian_pos_relative": 3,
        "follow_right_ee_rotation_6D_relative": 6,
        "follow_right_gripper": 1,
    }
    dataset_name = "LQ_DEX_HAND"
    normalizer = Normalizer.from_vectors(
        {dataset_name: torch.zeros(20)},
        {dataset_name: torch.ones(20)},
        clamp_normalized=False,
    )
    raw = torch.zeros(1, 4, 20)
    raw[:, :, 0] = torch.tensor([0.5, 1.0, 2.0, 3.0])
    normalized = normalizer.normalize_data(raw, [dataset_name])
    dof_mask = torch.ones_like(normalized)
    dof_mask[..., 9] = 0
    dof_mask[..., 19] = 0

    result = rebase_normalized_relative_action_chunks(
        normalized,
        normalizer,
        [dataset_name],
        dof,
        action_steps_per_chunk=2,
        num_chunks=2,
        dof_mask=dof_mask,
    )

    assert result.shape == (1, 4, 20)
    decoded = normalizer.unnormalize_data(result, [dataset_name])
    assert torch.equal(decoded[:, :2], raw[:, :2])
    assert torch.equal(decoded[:, 2:, 0], torch.tensor([[1.0, 2.0]]))
    assert torch.equal(result[..., 9], normalized[..., 9])
    assert torch.equal(result[..., 19], normalized[..., 19])


def _rotation_6d_z(degrees):
    radians = torch.deg2rad(torch.tensor(degrees, dtype=torch.float32))
    c, s = torch.cos(radians), torch.sin(radians)
    return torch.stack((c, -s, torch.zeros_like(c), s, c, torch.zeros_like(c)))


def test_a1_relative_pose_is_rebased_to_v0_boundary():
    dof = {
        "ee_cartesian_pos_relative": 3,
        "ee_rotation_6D_relative": 6,
        "gripper": 1,
    }
    actions = torch.zeros(1, 4, 10)
    actions[0, :, :3] = torch.tensor(
        [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    )
    actions[0, :, 3:9] = torch.stack(
        [_rotation_6d_z(angle) for angle in (45, 90, 180, 270)]
    )
    actions[0, :, 9] = torch.tensor([0.1, 0.2, 0.3, 0.4])

    rebased = rebase_relative_action_chunks(
        actions, dof, action_steps_per_chunk=2, num_chunks=2
    )
    assert torch.equal(rebased[:, :2], actions[:, :2])
    assert torch.allclose(
        rebased[0, 2:, :3], torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    )
    assert torch.allclose(rebased[0, 2, 3:9], _rotation_6d_z(90), atol=1e-5)
    assert torch.allclose(rebased[0, 3, 3:9], _rotation_6d_z(180), atol=1e-5)
    assert torch.equal(rebased[0, 2:, 9], actions[0, 2:, 9])


def test_x2robot_v2_prelocalized_chunks_skip_legacy_rebase():
    from wall_x.model.core.action.normalizer import Normalizer
    from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter

    adapter = object.__new__(VAPBaseAdapter)
    adapter.cfg = SimpleNamespace(
        _raw_data={"action_chunks_already_local": True},
        data=SimpleNamespace(dataset_type="x2robot_v2"),
        model=SimpleNamespace(
            training_mode="paired_ivava",
            action_steps_per_chunk=2,
            num_interleave_chunks=2,
        ),
        task=SimpleNamespace(dof_config={"ee_cartesian_pos_relative": 3}),
    )
    adapter.normalizer_action = Normalizer.from_vectors(
        {"robodojo_ee_v3": torch.zeros(3)},
        {"robodojo_ee_v3": torch.ones(3)},
        clamp_normalized=False,
    )
    local = torch.tensor(
        [[[0.5, 0.0, 0.0], [1.0, 0.0, 0.0],
          [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
    )
    prepared = adapter._prepare_x2robot_v2_actions(
        {
            "action": local * 2.0 - 1.0,
            "unnorm_action": local,
            "dof_mask": torch.ones_like(local),
            "dataset_name": ["robodojo_ee_v3"],
        }
    )

    assert torch.equal(prepared["unnorm_action"], local)
    assert torch.equal(prepared["action"], local * 2.0 - 1.0)
