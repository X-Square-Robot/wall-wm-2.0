"""video_required_views: rigs with fewer cameras get black tiles in a fixed order (base `video` untouched)."""
import numpy as np
import pytest

from x2robot_dataset_v2.processors.vision.base import BaseVisionProcessor
from x2robot_dataset_v2.processors.vision.video_vision_processor import VideoVisionProcessor
from x2robot_dataset_v2.processors.vision.video_vision_required_views import RequiredViewsVideoVisionProcessor

VIEWS = ["face_view", "left_wrist_view", "right_wrist_view"]


def _frames(n, h=48, w=64, value=200):
    return [np.full((h, w, 3), value, np.uint8) for _ in range(n)]


def _proc(**kw):
    return RequiredViewsVideoVisionProcessor(
        resize_mode="fixed", fixed_height=24, fixed_width=32, resolution={v: 0 for v in VIEWS}, required_views=VIEWS, **kw
    )


def test_missing_views_are_black_and_order_is_canonical():
    proc = _proc()
    # a two-camera rig listed in a non-canonical order: right wrist first, then face; no left wrist
    raw = {"rightImg": _frames(1 + 1 + 2), "faceImg": _frames(1 + 1 + 2, value=90)}
    out = proc.process(raw, {"rightImg": "right_wrist_view", "faceImg": "face_view"}, num_history=1, num_future=2)
    assert out["camera_names"] == VIEWS
    assert out["camera_valid_mask"] == [True, False, True]
    assert out["camera_raw_names"] == ["faceImg", "<black:left_wrist_view>", "rightImg"]
    for key, length in (("image_observations", 2), ("image_future", 2), ("image_sequence", 4)):
        assert [len(cam) for cam in out[key]] == [length] * 3
    black = np.asarray(out["image_observations"][1][0])
    assert black.shape == (24, 32, 3) and not black.any()
    face = np.asarray(out["image_observations"][0][-1])
    assert face.shape == (24, 32, 3) and int(face.mean()) == 90


def test_full_rig_is_untouched_but_reordered():
    proc = _proc()
    raw = {"leftImg": _frames(2), "rightImg": _frames(2), "faceImg": _frames(2)}
    out = proc.process(raw, {"leftImg": "left_wrist_view", "rightImg": "right_wrist_view", "faceImg": "face_view"}, num_history=0, num_future=1)
    assert out["camera_names"] == VIEWS and out["camera_valid_mask"] == [True, True, True]
    assert out["camera_raw_names"] == ["faceImg", "leftImg", "rightImg"]


def test_base_video_processor_is_untouched():
    proc = VideoVisionProcessor(resize_mode="fixed", fixed_height=24, fixed_width=32)
    out = proc.process({"rightImg": _frames(1)}, {"rightImg": "right_wrist_view"}, num_history=0, num_future=0)
    assert out["camera_names"] == ["right_wrist_view"] and "camera_valid_mask" not in out
    with pytest.raises(TypeError):
        VideoVisionProcessor(resize_mode="fixed", fixed_height=24, fixed_width=32, required_views=VIEWS)


def test_registered_type_resolves_from_config():
    proc = BaseVisionProcessor.from_config(
        {"type": "video_required_views", "params": {"resize_mode": "fixed", "fixed_height": 24, "fixed_width": 32,
                                                     "required_views": VIEWS, "missing_view_fill": "black"}}
    )
    assert isinstance(proc, RequiredViewsVideoVisionProcessor) and "camera_valid_mask" in proc.output_keys
    with pytest.raises(TypeError):
        BaseVisionProcessor.from_config({"type": "video_required_views", "params": {"resize_mode": "fixed", "fixed_height": 8, "fixed_width": 8}})


def test_black_fill_uses_the_per_camera_tile_size():
    proc = _proc(fixed_size_by_camera={"left_wrist_view": [12, 16]})
    out = proc.process({"faceImg": _frames(1)}, {"faceImg": "face_view"}, num_history=0, num_future=0)
    assert np.asarray(out["image_observations"][1][0]).shape == (12, 16, 3)
    assert np.asarray(out["image_observations"][2][0]).shape == (24, 32, 3)


def test_bad_config_is_refused():
    with pytest.raises(ValueError, match="required_views"):
        RequiredViewsVideoVisionProcessor(resize_mode="fixed", fixed_height=8, fixed_width=8, required_views=[])
    with pytest.raises(ValueError, match="missing_view_fill"):
        RequiredViewsVideoVisionProcessor(resize_mode="fixed", fixed_height=8, fixed_width=8, required_views=VIEWS, missing_view_fill="noise")
    with pytest.raises(ValueError, match="outside"):
        _proc().process({"topImg": _frames(1)}, {"topImg": "top_view"}, num_history=0, num_future=0)
