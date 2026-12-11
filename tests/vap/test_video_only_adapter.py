from types import SimpleNamespace

import torch

from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter


def test_paired_adapter_rebases_raw_a1_before_clipped_shared_normalization():
    from wall_x.model.core.action.normalizer import Normalizer

    adapter = object.__new__(VAPBaseAdapter)
    adapter.cfg = SimpleNamespace(
        model=SimpleNamespace(
            training_mode="paired_ivava",
            num_interleave_chunks=2,
            action_steps_per_chunk=2,
        ),
        data=SimpleNamespace(dataset_type="x2robot_v2"),
        task=SimpleNamespace(dof_config={"ee_cartesian_pos_relative": 3}),
    )
    adapter.normalizer_action = Normalizer.from_vectors(
        {"robotwin30_arx5": torch.zeros(3)},
        {"robotwin30_arx5": torch.full((3,), 0.5)},
        clamp_normalized=True,
    )
    raw = torch.zeros(1, 4, 3)
    raw[0, :, 0] = torch.tensor([0.2, 0.4, 0.6, 0.8])
    already_clipped = adapter.normalizer_action.normalize_data(raw, ["robotwin30_arx5"])
    original = {
        "action": already_clipped,
        "unnorm_action": raw,
        "dof_mask": torch.ones_like(raw),
        "dataset_name": ["robotwin30_arx5"],
    }

    prepared = adapter._prepare_x2robot_v2_actions(original)

    # A1 is first rebased from [0.6, 0.8] by the A0 boundary 0.4, giving
    # [0.2, 0.4], then normalized with one shared [D] q001/delta vector.
    assert torch.allclose(prepared["unnorm_action"][0, 2:, 0], torch.tensor([0.2, 0.4]))
    assert torch.allclose(
        prepared["action"][0, 2:, 0], torch.tensor([-0.2, 0.6]), atol=1e-6
    )


def test_paired_adapter_rebases_four_chunk_inference_trajectory():
    from wall_x.model.core.action.normalizer import Normalizer

    adapter = object.__new__(VAPBaseAdapter)
    adapter.cfg = SimpleNamespace(
        model=SimpleNamespace(
            training_mode="paired_ivava",
            num_interleave_chunks=2,
            action_steps_per_chunk=2,
        ),
        data=SimpleNamespace(dataset_type="x2robot_v2"),
        task=SimpleNamespace(dof_config={"ee_cartesian_pos_relative": 3}),
    )
    adapter.normalizer_action = Normalizer.from_vectors(
        {"robotwin30_arx5": torch.zeros(3)},
        {"robotwin30_arx5": torch.ones(3)},
        clamp_normalized=True,
    )
    raw = torch.zeros(1, 8, 3)
    raw[0, :, 0] = torch.arange(1, 9, dtype=torch.float32)
    original = {
        "action": adapter.normalizer_action.normalize_data(
            raw, ["robotwin30_arx5"]
        ),
        "unnorm_action": raw,
        "dof_mask": torch.ones_like(raw),
        "dataset_name": ["robotwin30_arx5"],
    }

    prepared = adapter._prepare_x2robot_v2_actions(original)

    assert torch.allclose(
        prepared["unnorm_action"][0, :, 0],
        torch.tensor([1, 2, 1, 2, 1, 2, 1, 2], dtype=torch.float32),
    )


def test_video_only_adapter_supplies_only_masked_shape_placeholders():
    adapter = object.__new__(VAPBaseAdapter)
    adapter.cfg = SimpleNamespace(
        action_dim=20,
        model=SimpleNamespace(
            training_mode="video_only",
            num_interleave_chunks=2,
            action_steps_per_chunk=40,
        ),
        task=SimpleNamespace(
            agent_pos_config={"left": 10, "right": 10},
        ),
    )
    pixels = torch.zeros(2, 40, 16, 16, 3, dtype=torch.uint8)
    original = {
        "obs": {"view1": pixels[:, :1]},
        "next_obs": {"view1": pixels},
        "instruction": ["one", "two"],
    }

    prepared = adapter._prepare_x2robot_v2_actions(original)

    assert "action" not in original
    assert prepared["action"].shape == (2, 80, 20)
    assert prepared["dof_mask"].shape == (2, 80, 20)
    assert prepared["action_valid_mask"].shape == (2, 80)
    assert prepared["obs"]["agent_pos"].shape == (2, 1, 20)
    assert prepared["action"].count_nonzero().item() == 0
    assert prepared["dof_mask"].count_nonzero().item() == 0
    assert prepared["action_valid_mask"].count_nonzero().item() == 0
