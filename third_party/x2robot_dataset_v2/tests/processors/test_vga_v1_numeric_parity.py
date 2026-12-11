"""Regression coverage for Wall-X x2robot_pack bit-exact compatibility."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode

from x2robot_dataset_v2.common.normalizer import MinMaxNormalizer
from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor
from x2robot_dataset_v2.processors.action.vga_event_action_processor import (
    VGAEventActionProcessor,
)
from x2robot_dataset_v2.processors.vision.video_vision_processor import (
    VideoVisionProcessor,
)


def test_vga_event_defaults_to_v1_numeric_parity() -> None:
    assert VGAEventActionProcessor().v1_numeric_parity is True
    assert VGAEventActionProcessor().numeric_compatibility == "wallx_v1"
    assert ActionProcessor().v1_numeric_parity is False
    assert ActionProcessor().numeric_compatibility == "native_v2"
    assert VGAEventActionProcessor(v1_numeric_parity=False).v1_numeric_parity is False


def test_numeric_compatibility_supports_new_name_and_legacy_alias() -> None:
    assert (
        ActionProcessor(numeric_compatibility="wallx_v1").v1_numeric_parity
        is True
    )
    assert (
        VGAEventActionProcessor(
            numeric_compatibility="native_v2"
        ).v1_numeric_parity
        is False
    )


def test_numeric_compatibility_rejects_conflicting_aliases() -> None:
    try:
        ActionProcessor(
            numeric_compatibility="native_v2",
            v1_numeric_parity=True,
        )
    except ValueError as exc:
        assert "select different action contracts" in str(exc)
    else:
        raise AssertionError("expected conflicting compatibility config to fail")


def test_minmax_stats_dtype_float32_matches_wallx_storage(tmp_path) -> None:
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(json.dumps({
        "robot": {
            "action": {"q001": [0.123456789], "delta_001": [0.987654321]}
        }
    }))
    normalizer = MinMaxNormalizer(
        str(stats_path),
        key_dims={"action": 1},
        stats_dtype="float32",
    )
    minimum, delta = normalizer._get_params(["action"], "robot")
    assert minimum.dtype == np.float32
    assert delta.dtype == np.float32


def test_v1_parity_keeps_zero_filled_normalized_action_and_explicit_mask(
    tmp_path,
) -> None:
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(json.dumps({
        "robot": {}
    }))
    processor = ActionProcessor(
        predict_action_keys={"missing_action": 1},
        obs_action_keys={},
        normalizer_config={
            "stats_file": str(stats_path),
            "min_key": "q001",
            "delta_key": "delta_001",
        },
        v1_numeric_parity=True,
    )

    result = processor._assemble_action_output(
        predict_slices=[np.array([[np.nan]], dtype=np.float64)],
        predict_present_mask=[False],
        obs_slices=[np.empty((1, 0), dtype=np.float64)],
        obs_present_mask=[],
        episode=SimpleNamespace(
            episode_type="robot", end_effector_type=None
        ),
        action_valid_mask=torch.ones(1, dtype=torch.bool),
        is_train=False,
        rng=None,
    )

    # Wall-X v1 derives dof_mask from the NaN first, then zero-fills and
    # normalizes. A missing stats key falls back to min=0/delta=1, so zero
    # normalizes/clips to -1 (the general v2 fallback would produce 0).
    assert torch.equal(result["dof_mask"], torch.zeros(1, 1))
    assert torch.equal(
        result["action"], torch.tensor([[-1.0]], dtype=torch.float64)
    )
    assert torch.isnan(result["unnorm_action"]).all()


def test_fixed_video_resize_is_v1_tensor_resize_bit_exact() -> None:
    rng = np.random.RandomState(7)
    frames = rng.randint(0, 256, size=(5, 11, 17, 3), dtype=np.uint8)
    processor = VideoVisionProcessor(
        resize_mode="fixed",
        fixed_height=12,
        fixed_width=20,
    )

    output = processor.process(
        {"faceImg": list(frames)},
        {"faceImg": "face_view"},
        num_history=0,
        num_future=4,
        is_train=False,
    )
    actual = torch.from_numpy(np.stack([
        np.asarray(image) for image in output["image_sequence"][0]
    ]))

    expected = F.resize(
        torch.from_numpy(frames).permute(0, 3, 1, 2),
        (12, 20),
        interpolation=InterpolationMode.BILINEAR,
    ).permute(0, 2, 3, 1)
    assert actual.dtype == expected.dtype == torch.uint8
    assert torch.equal(actual, expected)
