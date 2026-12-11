from __future__ import annotations

import torch

from wall_x.data.backends.synthetic_vap.build import (
    _LengthSyntheticVAPDataset,
    _collate_synthetic_vap,
)


def _dataset() -> _LengthSyntheticVAPDataset:
    return _LengthSyntheticVAPDataset(
        action_dim=5,
        state_dim=6,
        video_frames=4,
        action_steps=8,
        height=6,
        width=7,
        seed=11,
        length=3,
    )


def test_synthetic_vap_sample_shapes_and_dtypes():
    dataset = _dataset()
    assert len(dataset) == 3

    sample = dataset[1]
    assert sample["obs"]["view1"].shape == (1, 6, 7, 3)
    assert sample["obs"]["view2"].shape == (1, 6, 7, 3)
    assert sample["obs"]["view3"].shape == (1, 6, 7, 3)
    assert sample["obs"]["agent_pos"].shape == (1, 6)

    assert sample["next_obs"]["view1"].shape == (4, 6, 7, 3)
    assert sample["next_obs"]["view2"].shape == (4, 6, 7, 3)
    assert sample["next_obs"]["view3"].shape == (4, 6, 7, 3)

    assert sample["action"].shape == (8, 5)
    assert sample["dof_mask"].shape == (8, 5)
    assert sample["action_valid_mask"].shape == (8,)

    assert sample["obs"]["view1"].dtype == torch.uint8
    assert sample["next_obs"]["view1"].dtype == torch.uint8
    assert sample["obs"]["agent_pos"].dtype == torch.float32
    assert sample["action"].dtype == torch.float32
    assert sample["dof_mask"].dtype == torch.float32
    assert sample["action_valid_mask"].dtype == torch.float32

    assert sample["instruction"] == "pick up the object and place it in the box"
    assert sample["caption"] == "synthetic x2robot_dataset_v2 VAP benchmark"
    assert sample["dataset_name"] == "x2_synthetic"
    assert sample["camera_names"] == [
        "face_view",
        "left_wrist_view",
        "right_wrist_view",
    ]


def test_synthetic_vap_collate_shapes_and_metadata():
    dataset = _dataset()
    samples = [dataset[0], dataset[1], dataset[2]]
    batch = _collate_synthetic_vap(samples)

    assert batch["obs"]["view1"].shape == (3, 1, 6, 7, 3)
    assert batch["obs"]["view2"].shape == (3, 1, 6, 7, 3)
    assert batch["obs"]["view3"].shape == (3, 1, 6, 7, 3)
    assert batch["obs"]["agent_pos"].shape == (3, 1, 6)

    assert batch["next_obs"]["view1"].shape == (3, 4, 6, 7, 3)
    assert batch["next_obs"]["view2"].shape == (3, 4, 6, 7, 3)
    assert batch["next_obs"]["view3"].shape == (3, 4, 6, 7, 3)

    assert batch["action"].shape == (3, 8, 5)
    assert batch["dof_mask"].shape == (3, 8, 5)
    assert batch["action_valid_mask"].shape == (3, 8)

    assert batch["instruction"] == [sample["instruction"] for sample in samples]
    assert batch["caption"] == [sample["caption"] for sample in samples]
    assert batch["dataset_name"] == [sample["dataset_name"] for sample in samples]
    assert batch["camera_names"] == [sample["camera_names"] for sample in samples]


def test_synthetic_vap_dataset_is_deterministic():
    dataset = _dataset()
    first = dataset[2]
    second = dataset[2]

    assert torch.equal(first["obs"]["view1"], second["obs"]["view1"])
    assert torch.equal(first["next_obs"]["view1"], second["next_obs"]["view1"])
    assert torch.equal(first["action"], second["action"])
    assert torch.equal(first["obs"]["agent_pos"], second["obs"]["agent_pos"])
