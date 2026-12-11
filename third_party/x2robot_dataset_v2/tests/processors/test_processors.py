"""Unit tests for processors/ module.

All tests use synthetic / mock data and do not depend on real video files.
External heavy dependencies (torch, transformers) are handled via importorskip
or skipif where appropriate.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from dataclasses import replace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from x2robot_dataset_v2.common.episode import Episode


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_episode(
    path: str = "/data/robot0/task0/ep0",
    num_frames: int = 20,
    st_frame: int = 0,
    ed_frame: int = 20,
    episode_type: str = "domain_x",
    cam_mapping: Optional[Dict[str, str]] = None,
    instruction: Optional[str] = None,
    action_key_mapping: Optional[Dict[str, str]] = None,
    end_effector_type: Optional[str] = None,
) -> Episode:
    return Episode(
        path=path,
        num_frames=num_frames,
        st_frame=st_frame,
        ed_frame=ed_frame,
        length=ed_frame,
        episode_type=episode_type,
        task_name="others",
        cam_mapping=cam_mapping or {"cam0": "0"},
        instruction=instruction,
        action_key_mapping=action_key_mapping,
        end_effector_type=end_effector_type,
    )


def _make_frame(h: int = 240, w: int = 320) -> np.ndarray:
    """Create a synthetic HWC uint8 RGB frame."""
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


class _DummyImageProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, images, return_tensors="pt"):
        import torch

        assert return_tensors == "pt"
        images = list(images)
        self.calls.append(images)
        n = len(images)
        return {
            "pixel_values": torch.arange(n, dtype=torch.float32).unsqueeze(1),
            "image_grid_thw": torch.ones(n, 3, dtype=torch.long),
        }


class _DummyHFProcessor:
    def __init__(self, image_processor):
        self.image_processor = image_processor


# ===========================================================================
# TestVisionProcessor
# ===========================================================================

class TestVisionProcessor:
    """Tests for VisionProcessor."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torchvision")
        from x2robot_dataset_v2.processors.vision import (
            VisionProcessor,
            smart_resize,
        )
        self.VisionProcessor = VisionProcessor
        self.smart_resize = smart_resize

    def test_package_does_not_eager_import_model_specific_processors(self):
        import importlib
        import sys

        optional_modules = [
            "x2robot_dataset_v2.processors.vision.pi05_video_vision_processor",
            "x2robot_dataset_v2.processors.vision.qwen3_5_vision_processor",
            "x2robot_dataset_v2.processors.vision.fastwam_video_processor",
        ]
        for module_name in optional_modules:
            sys.modules.pop(module_name, None)

        import x2robot_dataset_v2.processors.vision as vision_pkg

        importlib.reload(vision_pkg)

        for module_name in optional_modules:
            assert module_name not in sys.modules

    def test_from_config_lazily_imports_model_specific_processor(self):
        import sys

        module_name = "x2robot_dataset_v2.processors.vision.qwen3_5_vision_processor"
        sys.modules.pop(module_name, None)

        from x2robot_dataset_v2.processors.vision import (
            BaseVisionProcessor,
            VISION_PROCESSOR_REGISTRY,
        )

        VISION_PROCESSOR_REGISTRY.pop("qwen3", None)
        VISION_PROCESSOR_REGISTRY.pop("qwen3_5", None)

        proc = BaseVisionProcessor.from_config({"type": "qwen3_5"})

        assert type(proc).__name__ == "Qwen3_5VideoVisionProcessor"
        assert module_name in sys.modules

    def test_from_config_lazily_imports_pi05_processor(self):
        import sys

        module_name = (
            "x2robot_dataset_v2.processors.vision.pi05_video_vision_processor"
        )
        sys.modules.pop(module_name, None)

        from x2robot_dataset_v2.processors.vision import (
            BaseVisionProcessor,
            VISION_PROCESSOR_REGISTRY,
        )

        VISION_PROCESSOR_REGISTRY.pop("pi05", None)
        proc = BaseVisionProcessor.from_config({"type": "pi05"})

        assert type(proc).__name__ == "Pi05VideoVisionProcessor"
        assert "pixel_values" in proc.output_keys
        assert module_name in sys.modules

    def test_vggt_processor_produces_separate_tensor(self):
        from x2robot_dataset_v2.processors.vision import VGGTVisionProcessor

        proc = VGGTVisionProcessor(image_resolution=64, mode="max_size")
        images = [
            [Image.fromarray(_make_frame(48, 64))],
            [Image.fromarray(_make_frame(64, 48))],
        ]

        result = proc({"image_observations": images})

        assert "vggt_images" in result
        assert "pixel_values" not in result
        assert "image_grid_thw" not in result
        assert result["vggt_images"].shape[0] == 2
        assert result["vggt_images"].shape[1] == 3
        assert result["vggt_images"].shape[-1] % 16 == 0
        assert result["vggt_images"].shape[-2] % 16 == 0

    def test_vggt_processor_factory_key_is_registered(self):
        from x2robot_dataset_v2.processors import _PROCESSOR_FACTORY_REGISTRY

        proc = _PROCESSOR_FACTORY_REGISTRY["vggt_vision"](
            {"type": "default", "params": {"image_resolution": 64}}
        )

        assert type(proc).__name__ == "VGGTVisionProcessor"
        assert proc.output_keys == frozenset({"vggt_images"})

    def test_init_defaults(self):
        proc = self.VisionProcessor()
        assert proc.image_factor == 28
        assert proc.min_pixels == 56 * 56
        assert proc.max_pixels == 1280 * 28 * 28
        assert proc.resolution == {}
        assert proc.cam_augmentation_args == {}

    def test_smart_resize_divisible_by_factor(self):
        for h, w, factor in [
            (224, 224, 28),
            (100, 200, 28),
            (480, 640, 28),
            (1, 1, 28),
        ]:
            rh, rw = self.smart_resize(h, w, factor=factor)
            assert rh % factor == 0, f"height {rh} not divisible by {factor}"
            assert rw % factor == 0, f"width {rw} not divisible by {factor}"

    def test_smart_resize_min_pixels(self):
        min_px = 56 * 56
        rh, rw = self.smart_resize(1, 1, factor=28, min_pixels=min_px)
        assert rh * rw >= min_px

    def test_smart_resize_max_pixels(self):
        max_px = 56 * 56 * 4
        rh, rw = self.smart_resize(10000, 10000, factor=28, max_pixels=max_px)
        assert rh * rw <= max_px * 1.5  # allow small overshoot due to rounding

    def test_process_returns_pil_images(self):
        proc = self.VisionProcessor()
        frame = _make_frame(240, 320)
        raw_frames = {"cam0": [frame]}
        cam_mapping = {"cam0": "0"}
        result = proc.process(raw_frames, cam_mapping, num_history=0, num_future=0, is_train=False)
        assert "image_observations" in result
        assert len(result["image_observations"]) == 1       # 1 camera
        assert len(result["image_observations"][0]) == 1    # 1 frame (current)
        assert isinstance(result["image_observations"][0][-1], Image.Image)

    def test_process_multi_cam(self):
        proc = self.VisionProcessor()
        frame = _make_frame(240, 320)
        raw_frames = {
            "cam0": [frame.copy()],
            "cam1": [frame.copy()],
            "cam2": [frame.copy()],
        }
        cam_mapping = {"cam0": "0", "cam1": "1", "cam2": "2"}
        result = proc.process(raw_frames, cam_mapping, num_history=0, num_future=0, is_train=False)
        assert len(result["image_observations"]) == 3  # 3 cameras

    def test_process_returns_future_images(self):
        proc = self.VisionProcessor()
        frame = _make_frame(240, 320)
        # 0 history + 1 current + 2 future frames
        raw_frames = {"cam0": [frame.copy(), frame.copy(), frame.copy()]}
        cam_mapping = {"cam0": "0"}
        result = proc.process(raw_frames, cam_mapping, num_history=0, num_future=2, is_train=False)
        assert len(result["image_future"]) == 1  # one camera
        assert len(result["image_future"][0]) == 2  # two future frames

    def test_resolution_constraint(self):
        """resolution param constrains image to at most target_size pixels on long side."""
        proc = self.VisionProcessor(resolution={"0": 112})
        frame = _make_frame(240, 320)
        raw_frames = {"cam0": [frame]}
        cam_mapping = {"cam0": "0"}
        result = proc.process(raw_frames, cam_mapping, num_history=0, num_future=0, is_train=False)
        img = result["image_observations"][0][-1]  # current = last in history
        w, h = img.size  # PIL size is (W, H)
        assert max(w, h) <= 112 * 2  # after smart_resize rounding, should be <=  target_size * factor_tolerance

    def test_process_returns_history_current_future(self):
        proc = self.VisionProcessor()
        # 2 history + 1 current + 3 future = 6 frames
        frames = [_make_frame() for _ in range(6)]
        raw_frames = {"cam0": frames}
        cam_mapping = {"cam0": "0"}
        result = proc.process(
            raw_frames, cam_mapping,
            num_history=2, num_future=3, is_train=False,
        )
        assert "image_observations" in result
        assert "image_future" in result
        assert len(result["image_observations"][0]) == 3  # 2 history + 1 current
        assert isinstance(result["image_observations"][0][-1], Image.Image)  # current is last
        assert len(result["image_future"][0]) == 3

    def test_process_auto_without_frame_index_result(self):
        """process_auto with frame_index_result=None uses num_history=0, num_future=0."""
        proc = self.VisionProcessor()
        frame = _make_frame()
        raw_frames = {"cam0": [frame]}
        cam_mapping = {"cam0": "0"}
        result = proc.process_auto(raw_frames, cam_mapping, frame_index_result=None, is_train=False)
        assert "image_observations" in result
        assert len(result["image_observations"][0]) == 1  # current only

    def test_process_auto_with_frame_index_result(self):
        """process_auto with frame_index_result extracts history/future counts."""
        proc = self.VisionProcessor()
        frames = [_make_frame() for _ in range(4)]  # 1 history + 1 current + 2 future
        raw_frames = {"cam0": frames}
        cam_mapping = {"cam0": "0"}
        frame_index_result = {
            "history_indices": [0],
            "future_indices": [2, 3],
        }
        result = proc.process_auto(
            raw_frames, cam_mapping,
            frame_index_result=frame_index_result, is_train=False,
        )
        assert "image_observations" in result
        assert len(result["image_observations"][0]) == 2  # 1 history + 1 current

    def test_cam_mapping_value_not_in_resolution_raises(self):
        """__call__ raises ValueError when cam_mapping maps to a type absent from resolution."""
        from unittest.mock import MagicMock
        from x2robot_dataset_v2.processors.vision.video_vision_processor import VideoVisionProcessor

        proc = VideoVisionProcessor(resolution={"cam_front": 224, "cam_wrist": 112})
        # Episode whose cam_mapping uses "cam_unknown" which is not in resolution
        episode = _make_episode(
            path="/data/task/ep0",
            cam_mapping={"cam0": "cam_front", "cam1": "cam_unknown"},
        )
        data = {
            "_episode": episode,
            "_frame_local_idx": 0,
            "_is_train": False,
        }
        with pytest.raises(ValueError, match="cam_mapping maps to camera types"):
            proc(data)

    def test_cam_mapping_value_all_in_resolution_no_raise(self):
        """__call__ does not raise when all cam_mapping values are in resolution."""
        import tempfile
        from unittest.mock import MagicMock, patch
        from x2robot_dataset_v2.processors.vision.video_vision_processor import VideoVisionProcessor

        proc = VideoVisionProcessor(resolution={"cam_front": 224, "cam_wrist": 112})
        episode = _make_episode(
            path="/data/task/ep0",
            cam_mapping={"cam0": "cam_front", "cam1": "cam_wrist"},
        )
        # Mock decoder to avoid needing real video files
        mock_decoder = MagicMock()
        mock_decoder.decode_frames.return_value = [_make_frame()]
        data = {
            "_episode": episode,
            "_frame_local_idx": 0,
            "_is_train": False,
            "_decoder": mock_decoder,
        }
        # Should not raise
        result = proc(data)
        assert "image_observations" in result


# ===========================================================================
# TestActionProcessor
# ===========================================================================

class TestActionProcessor:
    """Tests for ActionProcessor."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.action import ActionProcessor
        self.ActionProcessor = ActionProcessor

    def _make_json_episode(
        self,
        tmpdir: str,
        num_frames: int = 20,
        keys: Optional[List[str]] = None,
        key_values: Optional[Dict[str, List]] = None,
        end_effector_type: Optional[str] = None,
    ) -> Episode:
        """Create a temporary episode directory with a JSON file."""
        ep_name = "ep0"
        ep_path = os.path.join(tmpdir, ep_name)
        os.makedirs(ep_path, exist_ok=True)
        if keys is None:
            keys = ["joint_pos"]
        data: Dict[str, Any] = {}
        for k in keys:
            if key_values and k in key_values:
                data[k] = key_values[k]
            else:
                data[k] = [[float(i), float(i + 1)] for i in range(num_frames)]
        json_path = os.path.join(ep_path, f"{ep_name}.json")
        with open(json_path, "w") as f:
            json.dump(data, f)
        return _make_episode(
            path=ep_path,
            num_frames=num_frames,
            st_frame=0,
            ed_frame=num_frames,
            end_effector_type=end_effector_type,
        )

    def _write_action_sidecar(
        self,
        episode: Episode,
        matrix: np.ndarray,
        columns: List[Dict[str, Any]],
    ) -> None:
        ep_name = os.path.basename(episode.path)
        json_path = os.path.join(episode.path, f"{ep_name}.json")
        npy_path = os.path.splitext(json_path)[0] + ".npy"
        meta_path = f"{npy_path}.meta.json"
        matrix = np.ascontiguousarray(matrix)
        with open(npy_path, "wb") as f:
            np.save(f, matrix)
        meta = {
            "converter": "test",
            "converter_version": 1,
            "json_path": json_path,
            "npy_path": npy_path,
            "dtype": str(matrix.dtype),
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "frames": int(matrix.shape[0]),
            "dims": int(matrix.shape[1]),
            "columns": columns,
            "npy_size": os.path.getsize(npy_path),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f)

    def _velocity_processor(self):
        return self.ActionProcessor(
            predict_action_keys=["velocity_decomposed"],
            obs_action_keys=["velocity_decomposed"],
            action_horizon=4,
            low_dim_obs_horizon=1,
            compute_velocity_decomposed={
                "enabled": True,
                "source_keys": ["velocity_decomposed_odom"],
                "compute_from": "car_pose",
                "target_key": "velocity_decomposed",
                "compute_config": {},
            },
        )

    def test_sidecar_derives_velocity_from_odom(self):
        """The fast .npy path derives velocity_decomposed from *_odom (v1 priority).

        Regression: the sidecar loader used to skip the velocity derivation, so
        an npy that only stored velocity_decomposed_odom yielded NaN chassis.
        """
        proc = self._velocity_processor()
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=10, keys=["other"])
            odom = np.tile([0.1, 0.0, 0.2], (10, 1)).astype(np.float32)  # vx,vy,vyaw
            self._write_action_sidecar(
                ep, odom,
                [{"raw_key": "velocity_decomposed_odom", "start": 0, "end": 3, "dim": 3}],
            )
            action_data, _ = proc._load_actions(ep)
        assert proc._last_action_io_info["storage"] == "sidecar_npy"  # fast path
        assert action_data is not None and "velocity_decomposed" in action_data
        np.testing.assert_allclose(action_data["velocity_decomposed"], odom, atol=1e-6)

    def test_sidecar_velocity_absent_when_odom_invalid(self):
        """All-NaN odom (and no car_pose) -> velocity not derived, key skipped."""
        proc = self._velocity_processor()
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=10, keys=["other"])
            odom = np.full((10, 3), np.nan, dtype=np.float32)
            self._write_action_sidecar(
                ep, odom,
                [{"raw_key": "velocity_decomposed_odom", "start": 0, "end": 3, "dim": 3}],
            )
            action_data, _ = proc._load_actions(ep)
        # invalid odom -> velocity not spuriously derived (and an empty sidecar
        # result legitimately falls back to the JSON path).
        assert action_data is None or "velocity_decomposed" not in action_data

    def test_sidecar_derives_velocity_from_car_pose(self):
        """No usable odom -> derive velocity_decomposed from car_pose (v1 lowest priority).

        Exercises the compute_from path (process_car_pose_to_base_velocity) on the
        fast sidecar route -- the npy carries only car_pose, no odom/velocity.
        """
        proc = self._velocity_processor()  # source=odom, compute_from=car_pose
        n = 40
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=n, keys=["other"])
            # slow forward chassis motion: x += 0.01 m/frame @20Hz -> vx ~0.2 m/s,
            # well within the default velocity_limits; y, theta held at 0.
            car_pose = np.zeros((n, 3), dtype=np.float32)
            car_pose[:, 0] = np.arange(n) * 0.01
            self._write_action_sidecar(
                ep, car_pose,
                [{"raw_key": "car_pose", "start": 0, "end": 3, "dim": 3}],
            )
            action_data, _ = proc._load_actions(ep)
        assert proc._last_action_io_info["storage"] == "sidecar_npy"  # still fast path
        assert action_data is not None and "velocity_decomposed" in action_data
        vel = action_data["velocity_decomposed"]
        assert vel.shape == (n, 3)
        assert vel[5:, 0].mean() > 0.05          # forward body vx is positive
        assert np.abs(vel[:, 2]).max() < 0.1     # ~zero yaw

    def test_init_defaults(self):
        proc = self.ActionProcessor()
        assert proc.action_horizon == 10
        assert proc.low_dim_obs_horizon == 1
        assert proc.left_padding is True
        assert proc.right_padding is True
        assert proc.predict_action_keys == []
        assert proc.obs_action_keys == []

    def test_predict_window_length(self):
        """Output action tensor has exactly action_horizon steps."""
        import torch
        horizon = 5
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=horizon,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            result = proc.process(ep, frame_idx=5, local_idx=5)
        assert "action" in result
        assert "unnorm_action" in result
        action = result["action"]
        unnorm_action = result["unnorm_action"]
        assert action.shape[0] == horizon, (
            f"Expected {horizon} steps, got {action.shape[0]}"
        )
        assert unnorm_action.shape == action.shape, (
            f"unnorm_action shape {unnorm_action.shape} != action shape {action.shape}"
        )

    def test_obs_window_length(self):
        """Output obs tensor has exactly low_dim_obs_horizon steps."""
        import torch
        obs_horizon = 3
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=5,
            low_dim_obs_horizon=obs_horizon,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            result = proc.process(ep, frame_idx=10, local_idx=10)
        obs = result["obs"]["agent_pos"]
        assert obs.shape[0] == obs_horizon

    def test_left_padding_at_episode_start(self):
        """At episode start (local_idx=0), left-padding fills the obs window."""
        import torch
        obs_horizon = 3
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=5,
            low_dim_obs_horizon=obs_horizon,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            result = proc.process(ep, frame_idx=0, local_idx=0)
        obs = result["obs"]["agent_pos"]
        # All obs_horizon rows should be filled (left-padded with first frame)
        assert obs.shape[0] == obs_horizon
        # First row repeated due to left padding
        assert torch.allclose(obs[0], obs[1])

    def test_right_padding_at_episode_end(self):
        """At episode end, right-padding fills the action prediction window.

        We sample from a position with at least 1 future frame so that padding
        kicks in (not the very last frame which has 0 future frames).
        """
        import torch
        horizon = 5
        num_frames = 20
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=horizon,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=num_frames)
            # local_idx near the end but still has < horizon future frames
            # e.g. 2nd-to-last frame: only 1 future frame, rest are padded
            near_last = num_frames - 2  # index 18, has 1 future frame
            result = proc.process(
                ep, frame_idx=near_last,
                local_idx=near_last,
            )
        action = result["action"]
        unnorm_action = result["unnorm_action"]
        assert action.shape[0] == horizon
        assert unnorm_action.shape == action.shape
        # Remaining steps should be right-padded (last real frame repeated)
        assert torch.allclose(action[-1], action[-2])

    def test_iter_st_anchor_uses_full_context_for_future_window(self):
        import torch
        horizon = 5
        num_frames = 12
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=horizon,
            low_dim_obs_horizon=1,
        )
        proc.right_padding = False
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=num_frames)
            ep = replace(
                ep,
                no_static_frames=list(range(num_frames)),
                iter_st=0,
                iter_ed=num_frames - horizon,
                num_frames=num_frames - horizon,
            )
            local_idx = ep.num_frames - 1
            result = proc.process(ep, frame_idx=local_idx, local_idx=local_idx)

        action = result["action"]
        assert action.shape[0] == horizon
        expected = torch.tensor(
            [[float(i), float(i + 1)] for i in range(7, 12)],
            dtype=action.dtype,
        )
        assert torch.allclose(action, expected)

    def test_action_key_mapping(self):
        """action_key_mapping correctly remaps raw JSON keys to model keys."""
        import torch
        num_frames = 15
        raw_key = "raw_ee_pos"
        model_key = "ee_pos"
        proc = self.ActionProcessor(
            predict_action_keys=[model_key],
            obs_action_keys=[model_key],
            action_horizon=3,
            low_dim_obs_horizon=1,
            action_key_mapping={model_key: raw_key},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir,
                num_frames=num_frames,
                keys=[raw_key],
            )
            result = proc.process(ep, frame_idx=5, local_idx=5)
        assert "action" in result
        assert "unnorm_action" in result
        assert result["action"].shape[0] == 3
        assert result["unnorm_action"].shape == result["action"].shape

    def test_action_key_mapping_list_picks_first_present(self):
        """List-valued mapping picks the first candidate present in raw data."""
        num_frames = 15
        model_key = "ee_pos"
        first_key = "follow_left_position"
        second_key = "robot_left_pose_related_position_offset"

        # Distinct values per candidate so we can verify which one was picked.
        first_values = [[1.0, 1.0] for _ in range(num_frames)]
        second_values = [[9.0, 9.0] for _ in range(num_frames)]

        proc = self.ActionProcessor(
            predict_action_keys=[model_key],
            obs_action_keys=[model_key],
            action_horizon=3,
            low_dim_obs_horizon=1,
            action_key_mapping={model_key: [first_key, second_key]},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir,
                num_frames=num_frames,
                keys=[first_key, second_key],
                key_values={first_key: first_values, second_key: second_values},
            )
            result = proc.process(ep, frame_idx=5, local_idx=5)
        assert "unnorm_action" in result
        # Loader should have consumed the first candidate (1.0), not the second (9.0).
        unnorm = result["unnorm_action"].numpy()
        assert np.allclose(unnorm, 1.0), (
            f"expected first candidate values (1.0), got {unnorm}"
        )

    def test_action_key_mapping_list_falls_through_to_second(self):
        """When the first candidate is absent, loader falls back to the next."""
        num_frames = 15
        model_key = "ee_pos"
        first_key = "follow_left_position"
        second_key = "robot_left_pose_related_position_offset"

        proc = self.ActionProcessor(
            predict_action_keys=[model_key],
            obs_action_keys=[model_key],
            action_horizon=3,
            low_dim_obs_horizon=1,
            action_key_mapping={model_key: [first_key, second_key]},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            # Only the *second* candidate exists in the raw JSON.
            ep = self._make_json_episode(
                tmpdir,
                num_frames=num_frames,
                keys=[second_key],
            )
            result = proc.process(ep, frame_idx=5, local_idx=5)
        # Successful fall-through: action populated normally.
        assert "action" in result
        assert "unnorm_action" in result
        assert result["action"].shape[0] == 3

    def test_action_key_mapping_list_all_absent_skips_key(self):
        """No list candidate in raw_data → loader returns empty action dict.

        Verified at the ``_load_actions`` level: the same behaviour as a
        scalar-mapping miss (the key is dropped from ``action_data``).
        """
        num_frames = 15
        model_key = "ee_pos"

        proc = self.ActionProcessor(
            predict_action_keys=[model_key],
            obs_action_keys=[model_key],
            action_horizon=3,
            low_dim_obs_horizon=1,
            action_key_mapping={model_key: ["missing_a", "missing_b"]},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir,
                num_frames=num_frames,
                keys=["unrelated_key"],
            )
            obs, pred = proc._load_actions(ep)
        assert obs == {}
        assert pred == {}

    # ── 灵巧手 vendor 散射到人手 22 + 强制 vendor tag ──────────────────────
    def _hand_values(self, num_frames: int, dim: int) -> List[List[float]]:
        return [[float(j) for j in range(dim)] for _ in range(num_frames)]

    def test_hand_remap_scatter_placeholder_equiv(self, monkeypatch):
        """A deployment-provided table scatters raw axes onto their canonical slots."""
        import torch
        from x2robot_dataset_v2.processors.action import hand_joint_maps as hjm
        c2r = [0, 1, 2, 3, 4] + [None] * 17
        monkeypatch.setitem(hjm.HAND_REMAPS, "dexterous-synthetic",
                            {"raw_dof": 5, "canon_to_raw": c2r})
        hand_key = "follow_left_hand_joint_pos"
        proc = self.ActionProcessor(
            predict_action_keys={hand_key: 22},
            obs_action_keys={hand_key: 22},
            action_horizon=5,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir, num_frames=20, keys=[hand_key],
                key_values={hand_key: self._hand_values(20, 5)},
                end_effector_type="dexterous-synthetic",
            )
            result = proc.process(ep, frame_idx=5, local_idx=5)
        action = result["action"]
        assert action.shape == (5, 22), action.shape
        assert torch.isfinite(action[:, :5]).all()
        assert torch.isnan(action[:, 5:]).all()

    def test_hand_remap_missing_vendor_tag_raises(self):
        """灵巧手键存在但缺 end_effector_type → 强制报错。"""
        hand_key = "follow_left_hand_joint_pos"
        proc = self.ActionProcessor(
            predict_action_keys={hand_key: 22},
            obs_action_keys={hand_key: 22},
            action_horizon=4,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir, num_frames=20, keys=[hand_key],
                key_values={hand_key: self._hand_values(20, 19)},
                end_effector_type=None,   # 缺 tag
            )
            with pytest.raises(ValueError):
                proc.process(ep, frame_idx=5, local_idx=5)

    def test_hand_remap_absent_key_gripper_compat(self):
        """夹爪数据（无 follow_*_hand_joint_pos）：手键缺失 → NaN(22)，无需 vendor tag、不报错。

        覆盖夹爪 + 灵巧手混训：夹爪样本的手块整列 NaN，被 dof_mask 排除。
        """
        import torch
        hand_key = "follow_left_hand_joint_pos"
        proc = self.ActionProcessor(
            predict_action_keys={hand_key: 22},
            obs_action_keys={hand_key: 22},
            action_horizon=5,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            # 数据里只有夹爪式的别的键，没有手键；且没有 end_effector_type tag
            ep = self._make_json_episode(
                tmpdir, num_frames=20, keys=["follow_left_gripper"],
                end_effector_type=None,
            )
            result = proc.process(ep, frame_idx=5, local_idx=5)  # 不应抛错
        action = result["action"]
        assert action.shape == (5, 22)
        assert torch.isnan(action).all()   # 手键缺失 → 整块 NaN

    def test_hand_remap_raw_dof_mismatch_raises(self, monkeypatch):
        """A table declaring 5 raw axes rejects a 30-wide hand feature."""
        from x2robot_dataset_v2.processors.action import hand_joint_maps as hjm
        monkeypatch.setitem(hjm.HAND_REMAPS, "dexterous-synthetic",
                            {"raw_dof": 5, "canon_to_raw": [0, 1, 2, 3, 4] + [None] * 17})
        hand_key = "follow_left_hand_joint_pos"
        proc = self.ActionProcessor(
            predict_action_keys={hand_key: 22},
            obs_action_keys={hand_key: 22},
            action_horizon=4,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir, num_frames=20, keys=[hand_key],
                key_values={hand_key: self._hand_values(20, 30)},
                end_effector_type="dexterous-synthetic",
            )
            with pytest.raises(ValueError):
                proc.process(ep, frame_idx=5, local_idx=5)

    def test_hand_remap_true_scatter_interior_nan(self, monkeypatch):
        """非恒等散射：指定 raw→canonical，验证列搬运正确、未映射槽为 NaN。"""
        import torch
        from x2robot_dataset_v2.processors.action import hand_joint_maps as hjm
        # 临时 vendor：raw_dof=3，canon0←raw2, canon1=NaN, canon2←raw0, canon5←raw1，其余 None
        c2r = [2, None, 0] + [None, None, 1] + [None] * 16
        monkeypatch.setitem(hjm.HAND_REMAPS, "testhand",
                            {"raw_dof": 3, "canon_to_raw": c2r})
        hand_key = "follow_left_hand_joint_pos"
        proc = self.ActionProcessor(
            predict_action_keys={hand_key: 22},
            obs_action_keys={hand_key: 22},
            action_horizon=4,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            # 每帧 raw = [10, 20, 30]
            vals = [[10.0, 20.0, 30.0] for _ in range(20)]
            ep = self._make_json_episode(
                tmpdir, num_frames=20, keys=[hand_key],
                key_values={hand_key: vals}, end_effector_type="testhand",
            )
            result = proc.process(ep, frame_idx=5, local_idx=5)
        action = result["action"]
        assert action.shape == (4, 22)
        assert torch.allclose(action[:, 0], torch.full((4,), 30.0))   # canon0←raw2
        assert torch.isnan(action[:, 1]).all()                        # canon1 未映射
        assert torch.allclose(action[:, 2], torch.full((4,), 10.0))   # canon2←raw0
        assert torch.allclose(action[:, 5], torch.full((4,), 20.0))   # canon5←raw1
        assert torch.isnan(action[:, 3]).all() and torch.isnan(action[:, 21]).all()

    def test_assert_key_width_mismatch_raises(self):
        """非灵巧手键：存在但宽度≠声明维度 → 严格校验报错（不再尾补）。"""
        proc = self.ActionProcessor(
            predict_action_keys={"joint_pos": 5},   # 声明 5
            obs_action_keys={"joint_pos": 5},
            action_horizon=4,
            low_dim_obs_horizon=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir, num_frames=20, keys=["joint_pos"],
                key_values={"joint_pos": self._hand_values(20, 3)},  # 实际 3 ≠ 5
            )
            with pytest.raises(ValueError):
                proc.process(ep, frame_idx=5, local_idx=5)

    def test_no_json_returns_empty(self):
        """When JSON file doesn't exist, process() returns empty dict."""
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
        )
        ep = _make_episode(path="/nonexistent/robot/task/ep999")
        result = proc.process(ep, frame_idx=0, local_idx=0)
        assert result == {}

    def test_caching(self):
        """Action data is loaded once and cached."""
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=3,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=15)
            # Call twice - second time should use cache
            proc.process(ep, frame_idx=5, local_idx=5)
            proc.process(ep, frame_idx=6, local_idx=6)
        assert ep.path in proc._action_cache

    def test_action_sidecar_preferred_over_json(self):
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=4)
            matrix = np.array(
                [
                    [100.0, 101.0],
                    [102.0, 103.0],
                    [104.0, 105.0],
                    [106.0, 107.0],
                ],
                dtype=np.float32,
            )
            self._write_action_sidecar(
                ep,
                matrix,
                [{"raw_key": "joint_pos", "start": 0, "end": 2, "dim": 2}],
            )

            action_data, _ = proc._load_actions(ep)

        np.testing.assert_array_equal(action_data["joint_pos"], matrix)

    def test_action_sidecar_uses_action_key_mapping(self):
        proc = self.ActionProcessor(
            predict_action_keys=["ee_pos"],
            obs_action_keys=["ee_pos"],
            action_key_mapping={"ee_pos": "raw_ee_pos"},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(
                tmpdir,
                num_frames=4,
                keys=["raw_ee_pos"],
            )
            matrix = np.array(
                [
                    [10.0, 11.0, 12.0],
                    [13.0, 14.0, 15.0],
                    [16.0, 17.0, 18.0],
                    [19.0, 20.0, 21.0],
                ],
                dtype=np.float32,
            )
            self._write_action_sidecar(
                ep,
                matrix,
                [{"raw_key": "raw_ee_pos", "start": 0, "end": 3, "dim": 3}],
            )

            action_data, _ = proc._load_actions(ep)

        np.testing.assert_array_equal(action_data["ee_pos"], matrix)

    def test_action_sidecar_missing_required_field_falls_back_json(self):
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=4)
            self._write_action_sidecar(
                ep,
                np.zeros((4, 1), dtype=np.float32),
                [{"raw_key": "other_key", "start": 0, "end": 1, "dim": 1}],
            )

            action_data, _ = proc._load_actions(ep)

        expected = np.array([[float(i), float(i + 1)] for i in range(4)])
        np.testing.assert_array_equal(action_data["joint_pos"], expected)

    def test_action_sidecar_validation_report_records_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = os.path.join(tmpdir, "sidecar_validation.jsonl")
            proc = self.ActionProcessor(
                predict_action_keys=["joint_pos"],
                obs_action_keys=["joint_pos"],
                sidecar_validate_ratio=1.0,
                sidecar_validation_report_path=report_path,
            )
            ep = self._make_json_episode(tmpdir, num_frames=4)
            matrix = np.ones((4, 2), dtype=np.float32)
            self._write_action_sidecar(
                ep,
                matrix,
                [{"raw_key": "joint_pos", "start": 0, "end": 2, "dim": 2}],
            )

            proc._load_actions(ep)

            with open(report_path) as f:
                records = [json.loads(line) for line in f]

        assert len(records) == 1
        assert records[0]["ok"] is False
        assert records[0]["mismatches"][0]["key"] == "joint_pos"
        assert records[0]["mismatches"][0]["reason"] == "value_mismatch"

    def test_ar_action_sliced_from_action(self):
        """action_horizon_ar > 0 produces action_ar sliced from action."""
        import torch
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=5,
            low_dim_obs_horizon=1,
            action_horizon_ar=3,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            result = proc.process(ep, frame_idx=5, local_idx=5)
        assert "action_ar" in result
        assert result["action_ar"].shape[0] == 3
        # action_ar should be the first 3 steps of action
        assert torch.equal(result["action_ar"], result["action"][:3])

    def test_predict_action_keys_dict_form(self):
        """Dict-form predict/obs_action_keys are parsed into key list and _key_dims."""
        proc = self.ActionProcessor(
            predict_action_keys={"joint_pos": 7, "gripper": 1},
            obs_action_keys={"joint_pos": 7},
        )
        assert proc.predict_action_keys == ["joint_pos", "gripper"]
        assert proc.obs_action_keys == ["joint_pos"]
        assert proc._key_dims == {"joint_pos": 7, "gripper": 1}

    def test_key_dims_injected_to_normalizer(self):
        """key_dims from dict-form action keys are forwarded to build_action_normalizer."""
        with patch(
            "x2robot_dataset_v2.processors.action.action_processor.build_action_normalizer"
        ) as mock_build:
            mock_build.return_value = MagicMock()
            proc = self.ActionProcessor(
                predict_action_keys={"joint_pos": 7, "gripper": 1},
                normalizer_config={"type": "none"},
            )
        mock_build.assert_called_once()
        call_kwargs = mock_build.call_args
        # key_dims may be passed as keyword argument
        passed_key_dims = call_kwargs[1].get("key_dims")
        if passed_key_dims is None:
            # fallback: check positional args
            passed_key_dims = call_kwargs[0][1] if len(call_kwargs[0]) > 1 else None
        assert passed_key_dims == {"joint_pos": 7, "gripper": 1}

    def test_key_dims_fallback_overrides_stats_inference(self):
        """_infer_key_dim returns _key_dims value for keys absent from stats."""
        proc = self.ActionProcessor(
            predict_action_keys={"unknown_key_xyz": 9},
        )
        # _key_dims should contain the entry
        assert proc._key_dims.get("unknown_key_xyz") == 9
        # _infer_key_dim should return 9 (from _key_dims) not 1 (default fallback)
        assert proc._infer_key_dim("unknown_key_xyz") == 9

    # --- trunc_action_with_instruction --------------------------------------

    def test_trunc_default_is_off(self):
        """Default keeps the legacy behavior: period_ed is ignored."""
        proc = self.ActionProcessor()
        assert proc.trunc_action_with_instruction is False

    def test_trunc_clips_future_window_and_pads(self):
        """When enabled, future frames >= period_ed are dropped and the
        window is right-padded with the last valid value to keep horizon."""
        import torch
        horizon = 5
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=horizon,
            low_dim_obs_horizon=1,
            trunc_action_with_instruction=True,
        )
        # joint_pos[i] = [i, i+1] -- distinct per frame, easy to spot the cut.
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            # frame_idx=5 -> future indices [6,7,8,9,10]; period_ed=8
            # means we keep [6,7] then pad [7] thrice.
            result = proc.process(
                ep, frame_idx=5, local_idx=5, period_ed=8,
            )
        action = result["unnorm_action"]
        assert action.shape[0] == horizon
        # First two rows are real frames 6 and 7.
        assert torch.allclose(action[0], torch.tensor([6.0, 7.0]))
        assert torch.allclose(action[1], torch.tensor([7.0, 8.0]))
        # The remaining rows are right-padded copies of frame 7.
        for k in range(2, horizon):
            assert torch.allclose(action[k], action[1])

    def test_trunc_no_op_when_period_ed_beyond_horizon(self):
        """period_ed past the horizon end leaves the window untouched."""
        import torch
        horizon = 5
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=horizon,
            low_dim_obs_horizon=1,
            trunc_action_with_instruction=True,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            # future = [6..10]; period_ed=999 keeps everything.
            result = proc.process(
                ep, frame_idx=5, local_idx=5, period_ed=999,
            )
            ref = proc.process(ep, frame_idx=5, local_idx=5)
        assert torch.allclose(result["unnorm_action"], ref["unnorm_action"])

    def test_trunc_no_op_when_period_ed_none(self):
        """Switch on but no boundary -> behaves like the default path."""
        import torch
        horizon = 5
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=horizon,
            low_dim_obs_horizon=1,
            trunc_action_with_instruction=True,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            result = proc.process(ep, frame_idx=5, local_idx=5, period_ed=None)
            ref = proc.process(ep, frame_idx=5, local_idx=5)
        assert torch.allclose(result["unnorm_action"], ref["unnorm_action"])

    def test_trunc_disabled_ignores_period_ed(self):
        """Switch off -> period_ed is ignored even if provided."""
        import torch
        horizon = 5
        proc = self.ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon=horizon,
            low_dim_obs_horizon=1,
            trunc_action_with_instruction=False,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep = self._make_json_episode(tmpdir, num_frames=20)
            result = proc.process(ep, frame_idx=5, local_idx=5, period_ed=8)
            ref = proc.process(ep, frame_idx=5, local_idx=5)
        assert torch.allclose(result["unnorm_action"], ref["unnorm_action"])


# ===========================================================================
# TestTextProcessor
# ===========================================================================

class TestTextProcessor:
    """Tests for TextProcessor and its strategies."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from x2robot_dataset_v2.processors.text import (
            TextProcessor,
            MultimodalTextProcessor,
            TEXT_PROCESSOR_REGISTRY,
            register_text_processor,
        )
        self.TextProcessor = TextProcessor
        self.MultimodalTextProcessor = MultimodalTextProcessor
        self.TEXT_PROCESSOR_REGISTRY = TEXT_PROCESSOR_REGISTRY
        self.register_text_processor = register_text_processor

    def _ep_with_instruction(self, instruction: str = "pick up the cup") -> Episode:
        return _make_episode(instruction=instruction)

    def test_multimodal_text_processor_init(self):
        proc = self.MultimodalTextProcessor(system_prompt="You are helpful.")
        assert proc.system_prompt == "You are helpful."
        assert proc.cot_ratio == 0.0

    def test_multimodal_text_processor_fallback_to_instruction(self):
        proc = self.MultimodalTextProcessor()
        ep = self._ep_with_instruction("describe the scene")
        rng = random.Random(0)
        result = proc.process(ep, rng=rng)
        assert "prefix_text" in result
        assert "instruction_text" in result

    def test_multimodal_text_processor_normalizes_data_json_conversations(self):
        proc = self.MultimodalTextProcessor()
        ep = _make_episode(
            path="/data/topic",
            episode_type="x2_multimodal",
        )
        ep = replace(ep, img_path="/data/topic/image_0000.zip")

        with patch(
            "x2robot_dataset_v2.readers.multimodal_reader._load_data_json",
            return_value=[
                {
                    "image": ["image.jpg"],
                    "conversations": [
                        {"from": "human", "value": "<image> what is shown?"},
                        {"from": "gpt", "value": "a small object"},
                    ],
                }
            ],
        ):
            data = proc({
                "_episode": ep,
                "_frame_local_idx": 0,
                "_is_train": False,
                "_rng": random.Random(0),
            })

        assert "<|vision_start|><|image_pad|><|vision_end|>" in data["prefix_text"]
        assert "what is shown" in data["prefix_text"]
        assert "a small object" in data["prefix_text"]
        assert data["_expected_image_count"] == 1

    def test_registry_lookup(self):
        """Built-in processors are registered in TEXT_PROCESSOR_REGISTRY."""
        assert "multimodal" in self.TEXT_PROCESSOR_REGISTRY
        assert "wallx" in self.TEXT_PROCESSOR_REGISTRY
        assert "wallx_subtask" in self.TEXT_PROCESSOR_REGISTRY

    def test_registry_custom_processor(self):
        """register_text_processor decorator adds to registry."""
        from x2robot_dataset_v2.processors.text import BaseTextProcessor

        registry_key = "_test_custom_processor_xyz"

        @self.register_text_processor(registry_key)
        class _CustomProc(BaseTextProcessor):
            def process(self, episode, **kwargs):
                return {"instruction_text": "custom"}

        assert registry_key in self.TEXT_PROCESSOR_REGISTRY

    def test_from_config_simple(self):
        # SimpleTextProcessor was removed; direct construction is the equivalent.
        proc = self.TextProcessor()
        assert proc._strategy is None

    def test_from_config_multimodal(self):
        proc = self.TextProcessor.from_config({"type": "multimodal"})
        assert isinstance(proc._strategy, self.MultimodalTextProcessor)
        assert proc._strategy.dialogue_key == "dialogues"

    def test_from_config_multimodal_rejects_unknown_grounding_argument(self):
        with pytest.raises(TypeError, match="grounding_coord_format"):
            self.TextProcessor.from_config({
                "type": "multimodal",
                "params": {"grounding_coord_format": "pixel"},
            })

    def test_from_config_wallx_task_instruction(self):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = self.TextProcessor.from_config({"type": "wallx_task_instruction"})
        assert isinstance(proc._strategy, WallxTaskInstructionTextProcessor)

    def test_from_config_wallx_subtask(self):
        from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import (
            WallxSubtaskTextProcessor,
        )

        proc = self.TextProcessor.from_config({"type": "wallx_subtask"})
        assert isinstance(proc._strategy, WallxSubtaskTextProcessor)

    def test_from_config_wallx_task_instruction_augmented_replace_ratio(self):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = self.TextProcessor.from_config({
            "type": "wallx_task_instruction",
            "params": {"instruction_augmented_replace_ratio": 0.25},
        })
        assert isinstance(proc._strategy, WallxTaskInstructionTextProcessor)
        assert proc._strategy.instruction_augmented_replace_ratio == 0.25

    def test_from_config_wallx_task_instruction_base_key_prob(self):
        proc = self.TextProcessor.from_config({
            "type": "wallx_task_instruction",
            "params": {"base_instruction_key_prob": {"task_caption": 1.0}},
        })

        assert proc._strategy.base_instruction_key_prob == {"task_caption": 1.0}

    def test_from_config_wallx_augmented_replace_ratio(self):
        proc = self.TextProcessor.from_config({
            "type": "wallx",
            "params": {"instruction_augmented_replace_ratio": 0.25},
        })
        assert proc._strategy.instruction_augmented_replace_ratio == 0.25

    def test_from_config_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown text processor type"):
            self.TextProcessor.from_config({"type": "nonexistent_type_xyz"})

    def test_from_config_delegates_process(self):
        # Direct construction (no strategy) provides the same simple behaviour.
        proc = self.TextProcessor()
        ep = self._ep_with_instruction("hello world")
        result = proc.process(ep)
        assert result["instruction_text"] == "hello world"

    def test_get_frame_instruction_returns_period_ed(self):
        """Subtask boundary surfaces as ``end_frame + 1`` of the matched range."""
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )
        proc = WallxTextProcessor()
        info = {
            "instruction": "do task",
            "subtask_generation": {
                "0 5": "step 1",
                "5 10": "step 2",
            },
            # Second truncate_keys candidate; first match wins, this one is ignored.
            "distribute": {"5 12": "alt step 2"},
        }
        # frame_idx=7 lives in "5 10" -> period_ed = 10 + 1
        frame_info, period_ed = proc._get_frame_instruction(info, frame_idx=7)
        assert frame_info["instruction"] == "do task"
        assert frame_info["subtask_generation"] == "step 2"
        assert period_ed == 11

    def test_wallx_configured_domain_uses_robot_defaults(self):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        proc = WallxTextProcessor(
            robot_name_mapping={"synthetic_domain": "Synthetic Robot"},
            freq_mapping={"synthetic_domain": 32},
            robot_type_lookup_datasets=["synthetic_domain"],
            x2robot_id_to_name={"robot0": "Robot Zero"},
        )

        text = proc._build_embodied_prologue(
            "synthetic_domain",
            {"cam0": "face_view"},
            robot_id="robot0",
            uid="/data/robot0/task/ep0",
        )

        assert "Embodiment: Robot Zero" in text
        assert "Frequency: 32HZ" in text

        fallback_text = proc._build_embodied_prologue(
            "synthetic_domain",
            {"cam0": "face_view"},
            robot_id="unknown_robot",
            uid="/data/robot0/task/ep0",
        )

        assert "Embodiment: Synthetic Robot" in fallback_text

    def test_get_frame_instruction_no_truncate_match(self):
        """No matching truncate_key range -> period_ed is None."""
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )
        proc = WallxTextProcessor()
        info = {"instruction": "plain task"}
        frame_info, period_ed = proc._get_frame_instruction(info, frame_idx=3)
        assert frame_info["instruction"] == "plain task"
        assert period_ed is None

    def test_get_frame_instruction_filters_blank_and_truncates_long_text(self):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        proc = WallxTextProcessor()
        long_instruction = " ".join(f"word{i}" for i in range(130))
        info = {
            "instruction": f"  {long_instruction}  ",
            "distribute": {"0 10": "   "},
        }

        frame_info, period_ed = proc._get_frame_instruction(info, frame_idx=3)

        assert frame_info["instruction"] == " ".join(f"word{i}" for i in range(128))
        assert "distribute" not in frame_info
        assert period_ed is None

    def test_get_frame_instruction_sanitizes_instruction_lists(self):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        proc = WallxTextProcessor()
        long_instruction = " ".join(f"word{i}" for i in range(129))
        info = {
            "instruction": [
                "  pick up the cup  ",
                "",
                "   ",
                long_instruction,
            ],
        }

        frame_info, _ = proc._get_frame_instruction(info, frame_idx=3)

        assert frame_info["instruction"] == [
            "pick up the cup",
            " ".join(f"word{i}" for i in range(128)),
        ]

    def test_wallx_period_ed_follows_selected_instruction_key(self, monkeypatch):
        """Action truncation boundary follows the sampled instruction key."""
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )
        proc = WallxTextProcessor(
            instruction_key_prob={"distribute": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "do task",
            "subtask_generation": {
                "0 5": "step 1",
                "5 10": "step 2",
            },
            "distribute": {"5 12": "selected step"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "selected step"
        assert result["period_ed"] == 13
        assert "_selected_instruction_key" not in result

    def test_wallx_plain_instruction_does_not_inherit_subtask_period(
        self, monkeypatch,
    ):
        """Plain instruction selection should not use another key's boundary."""
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )
        proc = WallxTextProcessor(
            instruction_key_prob={"instruction": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "subtask_generation": {"5 10": "step 2"},
            "distribute": {"5 12": "alt step"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "global task"
        assert result["period_ed"] is None

    def test_wallx_replaces_instruction_with_augmented_when_ratio_one(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        proc = WallxTextProcessor(
            instruction_augmented_replace_ratio=1.0,
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "original task",
            "instruction_augmented": "augmented task",
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "augmented task"
        assert "Instruction: augmented task" in result["prefix_text"]

    def test_wallx_keeps_instruction_when_augmented_ratio_zero(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        proc = WallxTextProcessor(
            instruction_augmented_replace_ratio=0.0,
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "original task",
            "instruction_augmented": "augmented task",
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "original task"

    def test_wallx_augmented_replacement_falls_back_when_augmented_missing(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        proc = WallxTextProcessor(
            instruction_augmented_replace_ratio=1.0,
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "original task",
            "instruction_augmented": "   ",
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "original task"

    def test_wallx_augmented_replacement_applies_to_subtask_prompt(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        proc = WallxTextProcessor(
            instruction_augmented_replace_ratio=1.0,
            generate_subtask_ratio=1.0,
        )
        info = {
            "instruction": "original task",
            "instruction_augmented": "augmented task",
            "subtask_generation": {"5 10": "step 2"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["generate_subtask"] is True
        assert result["instruction_text"] == "augmented task"
        assert "Instruction: augmented task" in result["prefix_text"]

    @pytest.mark.parametrize("ratio", [-0.1, 1.1])
    def test_wallx_augmented_replace_ratio_validates_range(self, ratio):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )

        with pytest.raises(
            ValueError,
            match="instruction_augmented_replace_ratio must be between 0.0 and 1.0",
        ):
            WallxTextProcessor(instruction_augmented_replace_ratio=ratio)

    def test_wallx_subtask_prompt_does_not_emit_action_period(
        self, monkeypatch,
    ):
        """VQA/subtask generation does not truncate action labels."""
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )
        proc = WallxTextProcessor(generate_subtask_ratio=1.0)
        info = {
            "instruction": "global task",
            "subtask_generation": {"5 10": "step 2"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["generate_subtask"] is True
        assert result["period_ed"] is None

    def test_wallx_subtask_processor_always_builds_language_prompt(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import (
            WallxSubtaskTextProcessor,
        )

        proc = WallxSubtaskTextProcessor()
        info = {
            "instruction": "global task",
            "subtask_generation": {"5 10": "step 2"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["generate_subtask"] is True
        assert result["postfix_text"] == ""
        assert result["period_ed"] is None
        assert "Task: global task" in result["prefix_text"]
        assert "Instruction: global task" not in result["prefix_text"]
        assert "Predict the next action in language." in result["prefix_text"]
        assert "Predict the next action in robot action." not in result["prefix_text"]
        assert "<|action|>" not in result["prefix_text"]
        assert "step 2" in result["prefix_text"]

    def test_wallx_subtask_processor_samples_task_key(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import (
            WallxSubtaskTextProcessor,
        )

        proc = WallxSubtaskTextProcessor(
            base_instruction_key_prob={"task_caption": 1.0},
            subtask_target_keys=["human_segment_caption"],
        )
        info = {
            "instruction": "global task",
            "task_caption": {"5 10": "coarse task"},
            "human_segment_caption": {"5 10": "fine caption"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "Task: coarse task"
        assert "\nTask: coarse task\nPredict" in result["prefix_text"]
        assert "Task: global task" not in result["prefix_text"]
        assert "fine caption" in result["prefix_text"]

    def test_wallx_subtask_processor_configures_prediction_target_by_task_key(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import (
            WallxSubtaskTextProcessor,
        )

        proc = WallxSubtaskTextProcessor(
            base_instruction_key_prob={"task_caption": 1.0},
            subtask_target_keys=["human_segment_caption"],
            next_prediction_target={
                "instruction": "task",
                "task_caption": "subtask",
                "default": "action",
            },
        )
        info = {
            "instruction": "global task",
            "task_caption": {"5 10": "coarse task"},
            "human_segment_caption": {"5 10": "fine caption"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert "Predict the next subtask in language." in result["prefix_text"]
        assert "Predict the next action in language." not in result["prefix_text"]

    def test_wallx_subtask_processor_configures_prediction_target_string(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import (
            WallxSubtaskTextProcessor,
        )

        proc = WallxSubtaskTextProcessor(next_prediction_target="subtask")
        info = {
            "instruction": "global task",
            "subtask_generation": {"5 10": "step 2"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert "Predict the next subtask in language." in result["prefix_text"]

    def test_wallx_subtask_processor_accepts_legacy_noop_params(self):
        from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import (
            WallxSubtaskTextProcessor,
        )

        proc = WallxSubtaskTextProcessor(
            action_chunk_size=32,
            put_ar_predict_in_postfix=False,
            use_embodied_prompt_ratio=0.8,
            use_relative_action=True,
        )

        assert proc.base_instruction_key_prob == {"instruction": 1.0}

    def test_wallx_subtask_processor_requires_target(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import (
            WallxSubtaskTextProcessor,
        )

        proc = WallxSubtaskTextProcessor()
        info = {"instruction": "global task"}
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        with pytest.raises(ValueError, match="requires a subtask target"):
            proc.process(
                self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
            )

    def test_instruction_period_end_supports_v1_truncate_keys(self):
        from x2robot_dataset_v2.processors.text.wallx_text_processor import (
            WallxTextProcessor,
        )
        proc = WallxTextProcessor()
        info = {
            "instruction": "global task",
            "action_caption": {"5 9": "caption"},
        }

        period_ed = proc._get_instruction_period_end(
            info, frame_idx=7, instruction_key="action_caption",
        )

        assert period_ed == 10

    def test_wallx_task_instruction_base_only(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            base_instruction_only_ratio=1.0,
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "action_caption": {"5 9": "fine action"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "Task: global task"
        assert "\nTask: global task\nPredict" in result["prefix_text"]
        assert "Instruction: Task:" not in result["prefix_text"]
        assert "Instruction: fine action" not in result["prefix_text"]
        assert result["period_ed"] is None

    def test_instruction_path_empty_values_do_not_override_non_empty(
        self, tmp_path
    ):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        low_path = tmp_path / "low_instruction.json"
        high_path = tmp_path / "high_instruction.json"
        low_path.write_text(
            json.dumps(
                {
                    "instruction": "low task",
                    "action_caption": {"5 9": "low detail"},
                    "task_caption": {"5 9": ["low coarse"]},
                }
            ),
            encoding="utf-8",
        )
        high_path.write_text(
            json.dumps(
                {
                    "instruction": "  ",
                    "action_caption": {"5 9": ""},
                    "task_caption": {"5 9": []},
                }
            ),
            encoding="utf-8",
        )

        proc = WallxTaskInstructionTextProcessor(
            instruction_path=[str(high_path), str(low_path)],
            generate_subtask_ratio=0.0,
        )

        info = proc._get_instruction_info(_make_episode())

        assert info["instruction"] == "low task"
        assert info["action_caption"]["5 9"] == "low detail"
        assert info["task_caption"]["5 9"] == ["low coarse"]

    def test_instruction_path_non_empty_values_still_override_lower_priority(
        self, tmp_path
    ):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        low_path = tmp_path / "low_instruction.json"
        high_path = tmp_path / "high_instruction.json"
        low_path.write_text(
            json.dumps(
                {
                    "instruction": "",
                    "action_caption": {"5 9": ""},
                }
            ),
            encoding="utf-8",
        )
        high_path.write_text(
            json.dumps(
                {
                    "instruction": "high task",
                    "action_caption": {"5 9": "high detail"},
                }
            ),
            encoding="utf-8",
        )

        proc = WallxTaskInstructionTextProcessor(
            instruction_path=[str(high_path), str(low_path)],
            generate_subtask_ratio=0.0,
        )

        info = proc._get_instruction_info(_make_episode())

        assert info["instruction"] == "high task"
        assert info["action_caption"]["5 9"] == "high detail"

    def test_instruction_path_all_empty_key_is_omitted(self, tmp_path):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        instruction_path = tmp_path / "instruction.json"
        instruction_path.write_text(
            json.dumps(
                {
                    "instruction": "global task",
                    "subtask_generation": {
                        "0 5": "",
                        "5 9": "  ",
                    },
                    "action_caption": {
                        "0 5": "",
                        "5 9": "pick up the cup",
                    },
                }
            ),
            encoding="utf-8",
        )

        proc = WallxTaskInstructionTextProcessor(
            instruction_path=[str(instruction_path)],
            generate_subtask_ratio=0.0,
        )

        info = proc._get_instruction_info(_make_episode())

        assert info["instruction"] == "global task"
        assert "subtask_generation" not in info
        assert info["action_caption"] == {"5 9": "pick up the cup"}

    def test_instruction_path_scoped_empty_frame_values_keep_lower_priority(
        self, tmp_path
    ):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        low_path = tmp_path / "low_instruction.json"
        high_path = tmp_path / "high_instruction.json"
        low_path.write_text(
            json.dumps(
                {
                    "ep0": {
                        "instruction": "low task",
                        "action_caption": {"5 9": "low detail"},
                    }
                }
            ),
            encoding="utf-8",
        )
        high_path.write_text(
            json.dumps(
                {
                    "ep0": {
                        "instruction": "",
                        "action_caption": {"5 9": ""},
                    }
                }
            ),
            encoding="utf-8",
        )

        proc = WallxTaskInstructionTextProcessor(
            instruction_path=[str(high_path), str(low_path)],
            generate_subtask_ratio=0.0,
        )

        result = proc.process(
            _make_episode(path="/data/robot0/task0/ep0"),
            sample_name="ep0",
            frame_idx=7,
            rng=random.Random(0),
        )

        assert result["instruction_info"]["instruction"] == "low task"
        assert result["instruction_info"]["action_caption"]["5 9"] == "low detail"
        assert result["instruction_text"] == (
            "Task: low task\nInstruction: low detail"
        )

    def test_wallx_task_instruction_uses_augmented_base_task(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            instruction_augmented_replace_ratio=1.0,
            base_instruction_only_ratio=1.0,
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "instruction_augmented": "augmented task",
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "Task: augmented task"
        assert "Task: augmented task" in result["prefix_text"]

    def test_wallx_task_instruction_samples_task_key(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            base_instruction_only_ratio=1.0,
            base_instruction_key_prob={"task_caption": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "task_caption": {"5 9": "coarse task"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "Task: coarse task"
        assert "Task: global task" not in result["prefix_text"]
        assert result["period_ed"] is None

    def test_wallx_task_instruction_adds_detail_caption(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            base_instruction_only_ratio=0.0,
            sub_instruction_key_prob={"action_caption": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "action_caption": {"5 9": "fine action"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == (
            "Task: global task\nInstruction: fine action"
        )
        assert "\nTask: global task\nInstruction: fine action\nPredict" in (
            result["prefix_text"]
        )
        assert "Instruction: Task:" not in result["prefix_text"]
        assert result["period_ed"] == 10

    def test_wallx_task_instruction_default_adds_detail_caption(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            sub_instruction_key_prob={"action_caption": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "action_caption": {"5 9": "fine action"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == (
            "Task: global task\nInstruction: fine action"
        )
        assert result["period_ed"] == 10

    def test_wallx_task_instruction_missing_detail_falls_back(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            base_instruction_only_ratio=0.0,
            sub_instruction_key_prob={"action_caption": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "subtask_caption": {"5 9": "unconfigured detail"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "Task: global task"
        assert result["period_ed"] is None

    def test_wallx_task_instruction_without_task_omits_task_prefix(
        self, monkeypatch,
    ):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            base_instruction_only_ratio=0.0,
            sub_instruction_key_prob={"action_caption": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "action_caption": {"5 9": "fine action"},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == "Instruction: fine action"
        assert "Task:" not in result["prefix_text"]
        assert result["period_ed"] == 10

    def test_wallx_task_instruction_without_any_text_is_empty(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            base_instruction_only_ratio=0.0,
            sub_instruction_key_prob={"action_caption": 1.0},
            generate_subtask_ratio=0.0,
        )
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: {})

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] == ""
        assert "Task:" not in result["prefix_text"]
        assert result["period_ed"] is None

    def test_wallx_task_instruction_samples_detail_list(self, monkeypatch):
        from x2robot_dataset_v2.processors.text.wallx_task_text_processor import (
            WallxTaskInstructionTextProcessor,
        )

        proc = WallxTaskInstructionTextProcessor(
            base_instruction_only_ratio=0.0,
            sub_instruction_key_prob={"action_caption": 1.0},
            generate_subtask_ratio=0.0,
        )
        info = {
            "instruction": "global task",
            "action_caption": {"5 9": ["fine action", "alternate action"]},
        }
        monkeypatch.setattr(proc, "_get_instruction_info", lambda _ep: info)

        result = proc.process(
            self._ep_with_instruction(), frame_idx=7, rng=random.Random(0),
        )

        assert result["instruction_text"] in {
            "Task: global task\nInstruction: fine action",
            "Task: global task\nInstruction: alternate action",
        }
        assert result["period_ed"] == 10


# ===========================================================================
# TestGroundingProcessor
# ===========================================================================

class TestGroundingProcessor:
    """Tests for GroundingProcessor."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from x2robot_dataset_v2.processors.grounding import GroundingProcessor
        self.GroundingProcessor = GroundingProcessor

    def test_init(self):
        proc = self.GroundingProcessor()
        assert proc.point_format == "normalized"
        assert proc.inject_text is True
        assert proc.draw_on_image is False
        assert proc.model_type == "qwen2_5"
        assert proc.marker_radius == 5

    def test_init_custom_params(self):
        proc = self.GroundingProcessor(
            point_format="pixel",
            inject_text=False,
            draw_on_image=True,
            model_type="qwen2",
            marker_radius=10,
            marker_color=(0, 255, 0),
        )
        assert proc.point_format == "pixel"
        assert proc.inject_text is False
        assert proc.draw_on_image is True
        assert proc.model_type == "qwen2"
        assert proc.marker_radius == 10
        assert proc.marker_color == (0, 255, 0)

    def test_process_requires_action(self):
        """Processor raises AssertionError if no action in sample."""
        proc = self.GroundingProcessor()
        sample = {
            "resized_height": 224,
            "resized_width": 224,
            "prefix_text": "no grounding here",
        }
        # Without action data, process() still works (scale-only mode via __call__)
        result = proc(sample)
        assert result["prefix_text"] == "no grounding here"

    def test_process_requires_image_dims(self):
        """Without image dims, processor is a no-op."""
        proc = self.GroundingProcessor()
        sample = {
            "action": "some_action",
            "prefix_text": "no grounding here",
        }
        result = proc(sample)
        assert result["prefix_text"] == "no grounding here"

    def test_scale_bbox(self):
        """rescale_bbox scales coordinates proportionally."""
        proc = self.GroundingProcessor()
        # Original: 100x100, resized: 200x200 (scale 2x)
        bbox = np.array([[10.0, 20.0, 50.0, 80.0]])
        result = proc.rescale_bbox(bbox, 100, 100, 200, 200)
        expected = np.array([[20.0, 40.0, 100.0, 160.0]])
        np.testing.assert_allclose(result, expected)

    def test_scale_bbox_asymmetric(self):
        """rescale_bbox handles different x and y scales."""
        proc = self.GroundingProcessor()
        bbox = np.array([[10.0, 20.0, 50.0, 80.0]])
        # scale_x = 2.0, scale_y = 0.5
        result = proc.rescale_bbox(bbox, 200, 100, 100, 200)
        expected = np.array([[20.0, 10.0, 100.0, 40.0]])
        np.testing.assert_allclose(result, expected)

    def test_scale_bbox_1d_input(self):
        """rescale_bbox handles 1D input array."""
        proc = self.GroundingProcessor()
        bbox = np.array([10.0, 20.0, 50.0, 80.0])
        result = proc.rescale_bbox(bbox, 100, 100, 200, 200)
        assert result.shape == (1, 4)

    def test_rescale_points(self):
        """rescale_points scales 2D points by (scale_x, scale_y)."""
        proc = self.GroundingProcessor()
        pts = np.array([[100.0, 200.0], [50.0, 50.0]])
        result = proc.rescale_points(pts, 400, 400, 200, 200)
        expected = np.array([[50.0, 100.0], [25.0, 25.0]])
        np.testing.assert_allclose(result, expected)

    def test_project_3d_to_2d_without_extrinsics(self):
        """project_3d_to_2d projects points already in camera frame."""
        proc = self.GroundingProcessor()
        # Camera intrinsics: fx=fy=500, cx=cy=320
        K = np.array([
            [500, 0, 320],
            [0, 500, 240],
            [0, 0, 1],
        ], dtype=np.float64)
        # Point at (0, 0, 1) -> projects to (cx, cy) = (320, 240)
        pts_3d = np.array([[0.0, 0.0, 1.0]])
        pts_2d = proc.project_3d_to_2d(pts_3d, K)
        np.testing.assert_allclose(pts_2d, [[320.0, 240.0]], atol=1e-6)

    def test_extract_grounding_points(self):
        """extract_grounding_points parses point/box tags from text."""
        text = "Look at <point>[100, 200]</point> and <box>[10, 20, 50, 80]</box>."
        result = self.GroundingProcessor.extract_grounding_points(text)
        assert len(result) == 2
        assert result[0] == [100, 200]
        assert result[1] == [10, 20, 50, 80]

    def test_process_grounding_text_rescales_coords(self):
        """process_grounding_text rescales coordinates in text.

        The implementation clips output to [0, resized_dim - 1] for qwen2_5,
        so a point at y=200 scaled 2x to 400x400 image gives y=min(400,399)=399.
        """
        proc = self.GroundingProcessor(model_type="qwen2_5")
        text = "Look at <point>[50, 100]</point>."
        # Scale 2x: x=50*(400/200)=100, y=100*(400/200)=200 (both within bounds)
        result = proc.process_grounding_text(text, 200, 200, 400, 400)
        points = self.GroundingProcessor.extract_grounding_points(result)
        assert len(points) == 1
        assert points[0][0] == 100
        assert points[0][1] == 200

    def test_process_with_valid_sample_no_grounding_text(self):
        """Processor with valid sample but no grounding tags -> no change to text."""
        proc = self.GroundingProcessor(inject_text=True)
        sample = {
            "action": "dummy_action",
            "resized_height": 224,
            "resized_width": 224,
            "orig_height": 224,
            "orig_width": 224,
            "prefix_text": "no grounding coordinates here",
        }
        result = proc.process(sample)
        assert result["prefix_text"] == "no grounding coordinates here"


# ===========================================================================
# TestEpilogueProcessor
# ===========================================================================

class TestEpilogueProcessor:
    """Tests for EpilogueProcessor and its strategies."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue import (
            EpilogueProcessor,
            VLAEpilogueProcessor,
            VGEpilogueProcessor,
            MultimodalEpilogueProcessor,
            EPILOGUE_REGISTRY,
            register_epilogue,
        )
        self.EpilogueProcessor = EpilogueProcessor
        self.VLAEpilogueProcessor = VLAEpilogueProcessor
        self.VGEpilogueProcessor = VGEpilogueProcessor
        self.MultimodalEpilogueProcessor = MultimodalEpilogueProcessor
        self.EPILOGUE_REGISTRY = EPILOGUE_REGISTRY
        self.register_epilogue = register_epilogue

    def test_vla_epilogue_init(self):
        proc = self.VLAEpilogueProcessor(params={"max_seq_length": 1024, "state_bins": 128})
        assert proc.max_seq_length == 1024
        assert proc.state_bins == 128
        assert proc.tokenizer is None  # no tokenizer passed

    def test_vla_epilogue_init_defaults(self):
        proc = self.VLAEpilogueProcessor()
        assert proc.max_seq_length == 2048
        assert proc.state_bins == 256
        assert proc.visible_predict_ar_ratio == 0.0
        assert proc.action_horizon_ar == 0

    def test_vg_epilogue_init(self):
        proc = self.VGEpilogueProcessor(params={"max_seq_length": 4096})
        assert proc.max_seq_length == 4096
        assert proc.tokenizer is None

    def test_vg_epilogue_init_defaults(self):
        proc = self.VGEpilogueProcessor()
        assert proc.max_seq_length == 4096

    def test_multimodal_epilogue_init(self):
        proc = self.MultimodalEpilogueProcessor(params={"max_seq_length": 512})
        assert proc.max_seq_length == 512

    def test_multimodal_epilogue_init_defaults(self):
        proc = self.MultimodalEpilogueProcessor()
        assert proc.max_seq_length == 2048

    def test_registry_contains_built_ins(self):
        assert "vla" in self.EPILOGUE_REGISTRY
        assert "vg" in self.EPILOGUE_REGISTRY
        assert "multimodal" in self.EPILOGUE_REGISTRY

    def test_from_config_vla(self):
        proc = self.EpilogueProcessor.from_config({
            "type": "vla",
            "params": {"max_seq_length": 512},
        })
        assert isinstance(proc, self.VLAEpilogueProcessor)
        assert proc.max_seq_length == 512

    def test_from_config_vg(self):
        proc = self.EpilogueProcessor.from_config({"type": "vg"})
        assert isinstance(proc, self.VGEpilogueProcessor)

    def test_from_config_multimodal(self):
        proc = self.EpilogueProcessor.from_config({"type": "multimodal"})
        assert isinstance(proc, self.MultimodalEpilogueProcessor)

    def test_from_config_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown epilogue type"):
            self.EpilogueProcessor.from_config({"type": "nonexistent_xyz"})

    def test_repr(self):
        proc = self.VLAEpilogueProcessor(params={"max_seq_length": 1024})
        assert "VLAEpilogueProcessor" in repr(proc)

    def test_vla_inject_proprioception_keeps_configured_dataset_dims(self):
        import torch

        proc = self.VLAEpilogueProcessor(params={
            "state_bins": 10,
            "state_string_keep_dims_by_dataset": {"domain_r": [2, 9]},
        })
        batch = {
            "dataset_name": ["domain_r"],
            "prefix_text": ["state <|propri|>"],
            "obs": {
                "agent_pos": torch.tensor([[
                    [-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9],
                ]]),
            },
        }

        result = proc._inject_proprioception(batch)

        assert result["prefix_text"] == [
            "state -1 -1 2 -1 -1 -1 -1 -1 -1 9"
        ]

    def test_action_tokens_to_strings(self):
        """_action_tokens_to_strings converts token lists to action token strings."""
        tokens = [[0, 1, 255], [42, 100]]
        result = self.VLAEpilogueProcessor._action_tokens_to_strings(tokens)
        assert (
            result[0]
            == "<|action_token_0|><|action_token_1|><|action_token_255|><|im_end|>\n"
        )
        assert result[1] == "<|action_token_42|><|action_token_100|><|im_end|>\n"

    def test_vla_no_action_ar_strips_placeholder(self):
        """When action_ar not in batch, placeholder is stripped."""
        proc = self.VLAEpilogueProcessor(params={"action_horizon_ar": 0})
        batch = {
            "prefix_text": ["<|im_start|>assistant\n<|action_ar|><|im_end|>\nsome text"],
            "postfix_text": ["<|action_ar|><|im_end|>\npost text"],
        }
        result = proc._encode_and_replace_action_tokens(batch)
        for key in ("prefix_text", "postfix_text"):
            for text in result.get(key, []):
                assert "<|action_ar|>" not in text

    def test_vg_process_batch_requires_tokenizer(self):
        """process_batch raises when tokenizer_instance not provided."""
        proc = self.VGEpilogueProcessor()
        # Provide all REQUIRED_INPUT_KEYS so validate_inputs passes,
        # then the missing tokenizer triggers RuntimeError.
        proc_tmp = self.VGEpilogueProcessor()
        batch = {k: "dummy" for k in proc_tmp.REQUIRED_INPUT_KEYS}
        batch["prefix_text"] = ["hello"]
        batch["postfix_text"] = ["world"]
        with pytest.raises(RuntimeError, match="tokenizer_instance"):
            proc.process_batch(batch)

    def test_replace_image_placeholders_no_thw(self):
        """When image_grid_thw is absent, text is returned unchanged."""
        proc = self.VGEpilogueProcessor()
        batch = {
            "prefix_text": ["<|image_pad|> some text"],
        }
        result = proc._replace_image_placeholders(batch)
        # No image_grid_thw => placeholder kept as-is
        assert result["prefix_text"] == ["<|image_pad|> some text"]



# ===========================================================================
# TestWallxEpilogueProcessor
# ===========================================================================


class TestWallxEpilogueProcessor:
    """Tests for WallxEpilogueProcessor (registered as 'wallx')."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue import (
            EpilogueProcessor,
            WallxEpilogueProcessor,
            EPILOGUE_REGISTRY,
        )
        self.EpilogueProcessor = EpilogueProcessor
        self.WallxEpilogueProcessor = WallxEpilogueProcessor
        self.EPILOGUE_REGISTRY = EPILOGUE_REGISTRY

    # 1. Registry
    def test_wallx_in_registry(self):
        assert "wallx" in self.EPILOGUE_REGISTRY

    # 2. from_config
    def test_from_config_wallx(self):
        proc = self.EpilogueProcessor.from_config({"type": "wallx"})
        assert isinstance(proc, self.WallxEpilogueProcessor)

    def test_from_config_wallx_with_params(self):
        proc = self.EpilogueProcessor.from_config({
            "type": "wallx",
            "params": {"max_seq_length": 1024, "state_bins": 128},
        })
        assert isinstance(proc, self.WallxEpilogueProcessor)
        assert proc.max_seq_length == 1024
        assert proc.state_bins == 128

    # 3. REQUIRED_INPUT_KEYS
    def test_required_input_keys(self):
        # "action" is intentionally excluded: multimodal-only batches carry no
        # action data, so _prepare_actions guards with `if "action" in batch`.
        # Images are optional for text-only rows sharing a multimodal batch.
        expected = {"prefix_text", "postfix_text", "dataset_name"}
        proc = self.WallxEpilogueProcessor()
        assert proc.REQUIRED_INPUT_KEYS == frozenset(expected)

    # 4. validate_inputs
    def test_validate_inputs_missing_keys_raises(self):
        proc = self.WallxEpilogueProcessor()
        batch = {"prefix_text": ["hi"], "image_observations": []}
        with pytest.raises(ValueError, match="requires keys"):
            proc.validate_inputs(frozenset(batch.keys()))

    def test_validate_inputs_all_present_passes(self):
        proc = self.WallxEpilogueProcessor()
        batch = {
            "prefix_text": ["hi"],
            "postfix_text": ["bye"],
            "image_observations": [],
            "action": "dummy",
            "dataset_name": ["test"],
        }
        proc.validate_inputs(frozenset(batch.keys()))  # should not raise

    # 5. _prepare_actions
    def test_prepare_actions_with_flow_horizon(self):
        import torch
        proc = self.WallxEpilogueProcessor(params={"action_horizon": 4})
        B, T, D = 2, 8, 7
        action = torch.randn(B, T, D)
        # Put a NaN to test dof_mask
        action[0, 1, 2] = float("nan")
        batch = {"action": action}
        result = proc._prepare_actions(batch)
        assert "action_chunk" in result
        assert "dof_mask" in result
        assert result["action_chunk"].shape == (B, 4, D)
        assert result["dof_mask"].shape == (B, 4, D)
        # NaN should be replaced with 0.0
        assert not torch.isnan(result["action_chunk"]).any()
        # dof_mask should be 0 where NaN was
        assert result["dof_mask"][0, 1, 2] == 0.0

    def test_prepare_actions_no_flow_horizon(self):
        import torch
        proc = self.WallxEpilogueProcessor(params={"action_horizon": 0})
        batch = {"action": torch.randn(2, 8, 7)}
        result = proc._prepare_actions(batch)
        assert "action_chunk" not in result
        assert "dof_mask" not in result

    # 6. _prepare_proprioception
    def test_prepare_proprioception_replaces_placeholder(self):
        import torch
        proc = self.WallxEpilogueProcessor(params={"state_bins": 256})
        # Pre-normalized proprioception in [-1, 1]
        propri = torch.tensor([[[0.0, 0.5, -0.5]]])  # (1, 1, 3)
        batch = {
            "prefix_text": ["<|propri|> do something"],
            "proprioception": propri,
        }
        result = proc._prepare_proprioception(batch, is_train=False)
        # Placeholder should be replaced with space-separated bin indices
        assert "<|propri|>" not in result["prefix_text"][0]
        # The replacement should contain numbers
        parts = result["prefix_text"][0].split(" do something")[0].strip().split()
        assert len(parts) == 3  # 3 DOFs discretized
        for p in parts:
            assert p.lstrip("-").isdigit()

    def test_prepare_proprioception_keeps_configured_dataset_dims(self):
        import torch

        proc = self.WallxEpilogueProcessor(params={
            "state_bins": 10,
            "state_string_keep_dims_by_dataset": {"domain_r": [2, 9]},
        })
        batch = {
            "dataset_name": ["domain_r"],
            "prefix_text": ["state <|propri|>"],
            "proprioception": torch.tensor([[
                [-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9],
            ]]),
            "agent_pos_mask": torch.ones(1, 1, 10),
        }

        result = proc._prepare_proprioception(batch, is_train=False)

        assert result["prefix_text"] == [
            "state -1 -1 2 -1 -1 -1 -1 -1 -1 9"
        ]

    def test_prepare_proprioception_unconfigured_dataset_stays_compact(self):
        import torch

        proc = self.WallxEpilogueProcessor(params={
            "state_bins": 10,
            "state_string_keep_dims_by_dataset": {"domain_r": [2, 9]},
        })
        batch = {
            "dataset_name": ["domain_x"],
            "prefix_text": ["state <|propri|>"],
            "proprioception": torch.tensor([[[-0.9, -0.7, -0.5]]]),
            "agent_pos_mask": torch.ones(1, 1, 3),
        }

        result = proc._prepare_proprioception(batch, is_train=False)

        assert result["prefix_text"] == ["state 0 1 2"]

    def test_prepare_proprioception_keep_dims_respects_mask(self):
        import torch

        proc = self.WallxEpilogueProcessor(params={
            "state_bins": 10,
            "state_string_keep_dims_by_dataset": {"domain_r": [2, 9]},
        })
        agent_pos_mask = torch.ones(1, 1, 10)
        agent_pos_mask[0, 0, 9] = 0
        batch = {
            "dataset_name": ["domain_r"],
            "prefix_text": ["state <|propri|>"],
            "proprioception": torch.tensor([[
                [-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9],
            ]]),
            "agent_pos_mask": agent_pos_mask,
        }

        result = proc._prepare_proprioception(batch, is_train=False)

        assert result["prefix_text"] == [
            "state -1 -1 2 -1 -1 -1 -1 -1 -1 -1"
        ]

    def test_prepare_proprioception_keep_dims_respects_augmentation(self):
        import torch

        proc = self.WallxEpilogueProcessor(params={
            "state_bins": 10,
            "state_string_keep_dims_by_dataset": {"domain_r": [2, 9]},
            "state_augmentation_prob": 1.0,
            "state_augmentation_dims": [2],
        })
        batch = {
            "dataset_name": ["domain_r"],
            "prefix_text": ["state <|propri|>"],
            "proprioception": torch.tensor([[
                [-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9],
            ]]),
            "agent_pos_mask": torch.ones(1, 1, 10),
        }

        result = proc._prepare_proprioception(batch, is_train=True)

        assert result["prefix_text"] == [
            "state -1 -1 -1 -1 -1 -1 -1 -1 -1 9"
        ]

    def test_prepare_proprioception_keep_dims_validates_width(self):
        import torch

        proc = self.WallxEpilogueProcessor(params={
            "state_bins": 10,
            "state_string_keep_dims_by_dataset": {"domain_r": [3]},
        })
        batch = {
            "dataset_name": ["domain_r"],
            "prefix_text": ["state <|propri|>"],
            "proprioception": torch.tensor([[[-0.9, -0.7, -0.5]]]),
            "agent_pos_mask": torch.ones(1, 1, 3),
        }

        with pytest.raises(ValueError, match="out-of-range"):
            proc._prepare_proprioception(batch, is_train=False)

    def test_prepare_proprioception_no_placeholder_unchanged(self):
        import torch
        proc = self.WallxEpilogueProcessor()
        batch = {
            "prefix_text": ["no placeholder here"],
            "proprioception": torch.randn(1, 1, 7),
        }
        result = proc._prepare_proprioception(batch, is_train=False)
        assert result["prefix_text"] == ["no placeholder here"]

    # 7. _process_vision -- hf_processor_instance is None
    def test_process_vision_none_processor_unchanged(self):
        proc = self.WallxEpilogueProcessor()  # no hf_processor_instance
        batch = {"image_observations": ["dummy_image"], "prefix_text": ["hello"]}
        original_batch = batch.copy()
        result = proc._process_vision(batch)
        # Batch should be returned unchanged (no pixel_values added)
        assert "pixel_values" not in result
        assert result["image_observations"] == original_batch["image_observations"]

    def test_process_vision_history_disabled_current_only(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
        })
        batch = {
            "image_observations": [
                [["s0c0cur"], ["s0c1cur"]],
            ],
            "prefix_text": ["hello"],
        }

        result = proc._process_vision(batch)

        assert image_processor.calls == [["s0c0cur", "s0c1cur"]]
        assert result["pixel_values"].shape[0] == 2
        assert result["image_grid_thw"].shape == (2, 3)
        assert "pixel_values_history" not in result
        assert "image_grid_thw_history" not in result

    def test_process_vision_history_disabled_rejects_history_frames(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
        })
        batch = {
            "image_observations": [
                [["s0c0h0", "s0c0cur"], ["s0c1cur"]],
            ],
            "prefix_text": ["hello"],
        }

        with pytest.raises(ValueError, match="enable_image_history"):
            proc._process_vision(batch)

    def test_process_vision_history_enabled_outputs_qwen35_memory_fields(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
            "enable_image_history": True,
        })
        batch = {
            "image_observations": [
                [["s0c0h0", "s0c0h1", "s0c0cur"], ["s0c1h0", "s0c1h1", "s0c1cur"]],
                [["s1c0h0", "s1c0h1", "s1c0cur"]],
            ],
            "prefix_text": ["a", "b"],
        }

        result = proc._process_vision(batch)

        assert image_processor.calls[0] == ["s0c0cur", "s0c1cur", "s1c0cur"]
        assert image_processor.calls[1] == [
            "s0c0h0", "s0c0h1",
            "s0c1h0", "s0c1h1",
            "s1c0h0", "s1c0h1",
        ]
        assert result["pixel_values"].shape[0] == 3
        assert result["image_grid_thw"].shape == (3, 3)
        assert result["pixel_values_history"].shape[0] == 6
        assert result["image_grid_thw_history"].shape == (6, 3)
        assert result["history_image_mask"].shape == (3, 2)
        assert result["history_image_mask"].all()
        assert result["_image_history_frames_per_image"] == 2

    def test_process_vision_history_enabled_pads_missing_history_and_masks(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
            "enable_image_history": True,
        })
        batch = {
            "image_observations": [
                [["s0c0h0", "s0c0cur"], ["s0c1h0", "s0c1h1", "s0c1cur"]],
                [["s1c0cur"]],
            ],
            "prefix_text": ["hello", "world"],
        }

        result = proc._process_vision(batch)

        assert image_processor.calls[0] == ["s0c0cur", "s0c1cur", "s1c0cur"]
        assert image_processor.calls[1] == [
            "s0c0h0", "s0c0cur",
            "s0c1h0", "s0c1h1",
            "s1c0cur", "s1c0cur",
        ]
        assert result["pixel_values_history"].shape[0] == 6
        assert result["image_grid_thw_history"].shape == (6, 3)
        assert result["history_image_mask"].tolist() == [
            [True, False],
            [True, True],
            [False, False],
        ]
        assert result["_image_history_frames_per_image"] == 2

    def test_process_vision_history_drop_prob_drops_all_views_per_sample(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
            "enable_image_history": True,
            "image_history_drop_prob": 1.0,
        })
        batch = {
            "image_observations": [
                [["s0c0h0", "s0c0h1", "s0c0cur"], ["s0c1h0", "s0c1cur"]],
                [["s1c0h0", "s1c0h1", "s1c0cur"]],
            ],
            "_is_train": [True, True],
            "prefix_text": ["a", "b"],
        }

        result = proc._process_vision(batch)

        assert image_processor.calls[0] == ["s0c0cur", "s0c1cur", "s1c0cur"]
        assert image_processor.calls[1] == [
            "s0c0cur", "s0c0cur",
            "s0c1cur", "s0c1cur",
            "s1c0cur", "s1c0cur",
        ]
        assert result["history_image_mask"].tolist() == [
            [False, False],
            [False, False],
            [False, False],
        ]
        assert result["_image_history_drop_mask"] == [True, True]

    def test_process_vision_history_drop_prob_eval_does_not_drop(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
            "enable_image_history": True,
            "image_history_drop_prob": 1.0,
        })
        batch = {
            "image_observations": [
                [["s0c0h0", "s0c0h1", "s0c0cur"], ["s0c1h0", "s0c1h1", "s0c1cur"]],
            ],
            "_is_train": [False],
            "prefix_text": ["a"],
        }

        result = proc._process_vision(batch)

        assert image_processor.calls[1] == [
            "s0c0h0", "s0c0h1",
            "s0c1h0", "s0c1h1",
        ]
        assert result["history_image_mask"].tolist() == [
            [True, True],
            [True, True],
        ]
        assert result["_image_history_drop_mask"] == [False]

    def test_process_vision_history_mixed_action_multimodal_masks_mm_views(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
            "enable_image_history": True,
        })
        batch = {
            "image_observations": [
                [["a0c0h0", "a0c0h1", "a0c0cur"], ["a0c1h0", "a0c1cur"]],
                [["mm0img0"], ["mm0img1"]],
            ],
            "_source_type": ["action", "multimodal"],
            "_is_train": [True, True],
            "prefix_text": ["action", "multimodal"],
        }

        result = proc._process_vision(batch)

        assert image_processor.calls[0] == [
            "a0c0cur", "a0c1cur", "mm0img0", "mm0img1",
        ]
        assert image_processor.calls[1] == [
            "a0c0h0", "a0c0h1",
            "a0c1h0", "a0c1cur",
            "mm0img0", "mm0img0",
            "mm0img1", "mm0img1",
        ]
        assert result["history_image_mask"].tolist() == [
            [True, True],
            [True, False],
            [False, False],
            [False, False],
        ]
        assert result["_image_history_frames_per_image"] == 2
        assert result["_image_history_drop_mask"] == [False, False]

    def test_process_vision_history_multimodal_only_skips_history_outputs(self):
        image_processor = _DummyImageProcessor()
        proc = self.WallxEpilogueProcessor(params={
            "hf_processor_instance": _DummyHFProcessor(image_processor),
            "enable_image_history": True,
        })
        batch = {
            "image_observations": [
                [["mm0img0"], ["mm0img1"]],
                [["mm1img0"]],
            ],
            "_source_type": ["multimodal", "multimodal"],
            "_is_train": [True, True],
            "prefix_text": ["mm0", "mm1"],
        }

        result = proc._process_vision(batch)

        assert image_processor.calls == [["mm0img0", "mm0img1", "mm1img0"]]
        assert result["_images_per_sample"] == [2, 1]
        assert result["_image_history_frames_per_image"] == 0
        assert result["_image_history_drop_mask"] == [False, False]
        assert "pixel_values_history" not in result
        assert "image_grid_thw_history" not in result
        assert "history_image_mask" not in result

    def test_process_vision_history_drop_prob_rejects_invalid_value(self):
        with pytest.raises(ValueError, match="image_history_drop_prob"):
            self.WallxEpilogueProcessor(params={
                "enable_image_history": True,
                "image_history_drop_prob": 1.5,
            })

    # 8. _encode_ar_actions -- action_horizon_ar == 0
    def test_encode_ar_actions_zero_horizon_strips_placeholder(self):
        proc = self.WallxEpilogueProcessor(params={"action_horizon_ar": 0})
        batch = {
            "prefix_text": ["text with <|action_ar|><|im_end|>\n remaining"],
            "postfix_text": ["post <|action_ar|><|im_end|>\n text"],
        }
        result = proc._encode_ar_actions(batch)
        for key in ("prefix_text", "postfix_text"):
            for text in result[key]:
                assert "<|action_ar|>" not in text

    def test_encode_ar_actions_no_action_ar_key_strips_placeholder(self):
        proc = self.WallxEpilogueProcessor(params={"action_horizon_ar": 5})
        batch = {
            "prefix_text": ["text <|action_ar|><|im_end|>\n end"],
        }
        # action_ar key missing from batch
        result = proc._encode_ar_actions(batch)
        assert "<|action_ar|>" not in result["prefix_text"][0]

    def test_encode_ar_actions_uses_action_ar_row_indices(self):
        import torch

        class _ActionTokenizer:
            def encode_to_tokens(self, action_ar, dof_mask=None, obs_state=None):
                assert action_ar.shape[0] == 1
                assert obs_state.shape[0] == 1
                return [[7, 8]]

        proc = self.WallxEpilogueProcessor(params={
            "action_horizon_ar": 1,
            "action_tokenizer_instance": _ActionTokenizer(),
        })
        batch = {
            "prefix_text": ["multimodal row", "<|action_ar|><|im_end|>\n"],
            "dataset_name": ["x2_multimodal", "domain_e"],
            "_action_ar_sample_indices": [1],
            "action_ar": torch.zeros(1, 1, 2),
            "proprioception": torch.zeros(1, 1, 2),
        }

        result = proc._encode_ar_actions(batch)

        assert result["prefix_text"][0] == "multimodal row"
        assert result["prefix_text"][1] == (
            "<|action_token_7|><|action_token_8|><|im_end|>\n"
        )

    def test_encode_ar_actions_rejects_placeholder_row_mismatch_before_encode(self):
        import torch

        class _ActionTokenizer:
            def encode_to_tokens(self, action_ar, dof_mask=None, obs_state=None):
                raise AssertionError("alignment should fail before tokenization")

        proc = self.WallxEpilogueProcessor(params={
            "action_horizon_ar": 1,
            "action_tokenizer_instance": _ActionTokenizer(),
        })
        batch = {
            "prefix_text": ["bad <|action_ar|><|im_end|>\n", "action row"],
            "dataset_name": ["x2_multimodal", "domain_e"],
            "_action_ar_sample_indices": [1],
            "action_ar": torch.zeros(1, 1, 2),
        }

        with pytest.raises(ValueError, match="AR action alignment mismatch"):
            proc._encode_ar_actions(batch)

    def test_encode_ar_actions_crops_when_tokenizer_requires_crop(self):
        import torch

        class _ActionTokenizer:
            needs_action_crop = True

            def encode_to_tokens(self, action_ar, dof_mask=None, obs_state=None):
                assert isinstance(action_ar, list)
                assert len(action_ar) == 1
                assert action_ar[0].shape == (2, 2)
                assert dof_mask.shape == (1, 4, 3)
                assert obs_state.shape == (1, 1, 3)
                return [[3, 4]]

        proc = self.WallxEpilogueProcessor(params={
            "action_horizon_ar": 4,
            "freq_mapping": {"slow_action": 2},
            "action_tokenizer_instance": _ActionTokenizer(),
        })
        action_ar = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
        action_ar[0, 0, 1] = float("nan")
        batch = {
            "prefix_text": ["multimodal", "<|action_ar|><|im_end|>\n"],
            "dataset_name": ["x2_multimodal", "slow_action"],
            "_action_ar_sample_indices": [1],
            "action_ar": action_ar,
            "proprioception": torch.zeros(1, 1, 3),
        }

        result = proc._encode_ar_actions(batch)

        assert result["prefix_text"][1] == (
            "<|action_token_3|><|action_token_4|><|im_end|>\n"
        )

    def test_encode_ar_actions_keeps_tensor_when_tokenizer_does_not_crop(self):
        import torch

        class _ActionTokenizer:
            needs_action_crop = False

            def encode_to_tokens(self, action_ar, dof_mask=None, obs_state=None):
                assert isinstance(action_ar, torch.Tensor)
                assert action_ar.shape == (1, 4, 3)
                assert dof_mask.shape == (1, 4, 3)
                return [[5]]

        proc = self.WallxEpilogueProcessor(params={
            "action_horizon_ar": 4,
            "freq_mapping": {"slow_action": 2},
            "action_tokenizer_instance": _ActionTokenizer(),
        })
        batch = {
            "prefix_text": ["<|action_ar|><|im_end|>\n"],
            "dataset_name": ["slow_action"],
            "action_ar": torch.zeros(1, 4, 3),
        }

        result = proc._encode_ar_actions(batch)

        assert result["prefix_text"][0] == "<|action_token_5|><|im_end|>\n"

    # 9. No normalizer
    def test_no_normalizer_attributes(self):
        proc = self.WallxEpilogueProcessor()
        assert not hasattr(proc, "normalizer_action")
        assert not hasattr(proc, "normalizer_propri")

    def test_no_normalizer_even_with_params(self):
        proc = self.WallxEpilogueProcessor(params={"state_bins": 128})
        assert not hasattr(proc, "normalizer_action")
        assert not hasattr(proc, "normalizer_propri")

    def test_filter_subtask_actions_uses_original_rows_in_mixed_batch(self):
        import torch

        proc = self.WallxEpilogueProcessor()
        batch = {
            "dataset_name": ["x2_multimodal", "domain_e", "domain_x"],
            "_action_sample_indices": [1, 2],
            "generate_subtask": [False, True],
            "action_chunk": torch.arange(4, dtype=torch.float32).reshape(2, 2, 1),
            "dof_mask": torch.ones(2, 2, 1),
            "action_ar": torch.arange(2, dtype=torch.float32).reshape(2, 1, 1),
        }

        result = proc._filter_subtask_actions(batch)

        assert result["dataset_name"] == [
            "x2_multimodal",
            "domain_e",
            "x2_subtask_generation",
        ]
        assert result["_action_sample_indices"] == [1]
        assert result["_action_ar_sample_indices"] == [1]
        assert result["action_chunk"].shape == (1, 2, 1)
        assert torch.equal(
            result["action_chunk"],
            torch.tensor([[[0.0], [1.0]]]),
        )
        assert result["action_ar"].shape == (1, 1, 1)

    def test_drop_actionless_prompt_rows_remaps_compact_indices(self):
        import torch

        proc = self.WallxEpilogueProcessor()
        batch = {
            "_batch_sample_count": 4,
            "prefix_text": [
                "<|action_ar|><|im_end|>\n",
                "<|action_ar|><|im_end|>\n",
                "<|action_ar|><|im_end|>\n",
                "<|action_ar|><|im_end|>\n",
            ],
            "postfix_text": [
                "<|action|>",
                "<|action|>",
                "<|action|>",
                "<|action|>",
            ],
            "dataset_name": ["domain_r", "domain_r", "domain_r", "domain_r"],
            "uid": ["u0", "u1", "u2", "u3"],
            "frame_idx": [10, 11, 12, 13],
            "_action_sample_indices": [0, 1, 3],
            "_action_ar_sample_indices": [0, 1, 3],
            "_proprioception_sample_indices": [0, 1, 3],
            "action": torch.zeros(3, 2, 1),
            "action_ar": torch.zeros(3, 2, 1),
            "proprioception": torch.zeros(3, 1, 1),
        }

        result = proc._drop_actionless_prompt_rows(batch)

        assert result["_batch_sample_count"] == 3
        assert result["uid"] == ["u0", "u1", "u3"]
        assert result["frame_idx"] == [10, 11, 13]
        assert result["_action_sample_indices"] == [0, 1, 2]
        assert result["_action_ar_sample_indices"] == [0, 1, 2]
        assert result["_proprioception_sample_indices"] == [0, 1, 2]
        assert result["action"].shape == (3, 2, 1)
        assert result["action_ar"].shape == (3, 2, 1)

    def test_filter_subtask_actions_accepts_full_batch_flags(self):
        import torch

        proc = self.WallxEpilogueProcessor()
        batch = {
            "dataset_name": ["x2_multimodal", "domain_e", "domain_x"],
            "_action_sample_indices": [1, 2],
            "generate_subtask": [False, False, True],
            "action_chunk": torch.arange(4, dtype=torch.float32).reshape(2, 2, 1),
            "dof_mask": torch.ones(2, 2, 1),
        }

        result = proc._filter_subtask_actions(batch)

        assert result["dataset_name"][2] == "x2_subtask_generation"
        assert result["_action_sample_indices"] == [1]
        assert result["action_chunk"].shape == (1, 2, 1)

    def test_filter_subtask_actions_keeps_proprioception_aligned(self):
        import torch

        proc = self.WallxEpilogueProcessor(params={"state_bins": 10})
        batch = {
            "dataset_name": ["domain_x", "domain_x"],
            "prefix_text": ["subtask no state", "normal <|propri|>"],
            "generate_subtask": [True, False],
            "action_chunk": torch.zeros(2, 1, 1),
            "dof_mask": torch.ones(2, 1, 1),
            "action_ar": torch.zeros(2, 1, 1),
            "proprioception": torch.tensor([
                [[-0.9, -0.7]],
                [[0.7, 0.9]],
            ]),
            "agent_pos_mask": torch.ones(2, 1, 2),
        }

        result = proc._filter_subtask_actions(batch)

        assert result["_action_sample_indices"] == [1]
        assert result["_action_ar_sample_indices"] == [1]
        assert result["_proprioception_sample_indices"] == [1]
        assert result["_agent_pos_mask_sample_indices"] == [1]
        assert result["action_ar"].shape[0] == result["proprioception"].shape[0] == 1
        assert result["proprioception"].shape == (1, 1, 2)
        assert torch.equal(
            result["proprioception"],
            torch.tensor([[[0.7, 0.9]]]),
        )

        result = proc._prepare_proprioception(result, is_train=False)
        assert result["prefix_text"] == ["subtask no state", "normal 8 9"]

    def test_prepare_proprioception_keep_dims_uses_original_rows_after_filter(self):
        import torch

        proc = self.WallxEpilogueProcessor(params={
            "state_bins": 10,
            "state_string_keep_dims_by_dataset": {"domain_r": [1]},
        })
        batch = {
            "dataset_name": ["x2_multimodal", "domain_r", "domain_x"],
            "prefix_text": ["mm no state", "rd <|propri|>", "subtask no state"],
            "_action_sample_indices": [1, 2],
            "generate_subtask": [False, True],
            "action_chunk": torch.zeros(2, 1, 1),
            "dof_mask": torch.ones(2, 1, 1),
            "action_ar": torch.zeros(2, 1, 1),
            "proprioception": torch.tensor([
                [[-0.9, 0.9]],
                [[0.7, -0.7]],
            ]),
            "agent_pos_mask": torch.ones(2, 1, 2),
        }

        result = proc._filter_subtask_actions(batch)
        result = proc._prepare_proprioception(result, is_train=False)

        assert result["prefix_text"] == [
            "mm no state",
            "rd -1 9",
            "subtask no state",
        ]

    def test_build_wallx_masks_uses_action_rows_for_mixed_batch(self):
        import torch

        class _Tok:
            pad_token_id = 0
            eos_token_id = 2

            def convert_tokens_to_ids(self, token):
                if token == "<|action|>":
                    return 99
                return None

        proc = self.WallxEpilogueProcessor(params={
            "action_horizon": 4,
            "freq_mapping": {
                "x2_multimodal": 1,
                "slow_action": 2,
                "fast_action": 3,
            },
        })
        proc.tokenizer = _Tok()
        batch = {
            "input_ids": torch.tensor([
                [10, 11, 0, 0, 0, 0],
                [99, 99, 99, 99, 0, 0],
                [12, 99, 99, 99, 99, 0],
            ]),
            "dataset_name": ["x2_multimodal", "slow_action", "fast_action"],
            "_action_sample_indices": [1, 2],
            "dof_mask": torch.ones(2, 4, 1),
        }

        result = proc._build_wallx_masks(batch)

        assert torch.equal(
            result["flow_loss_mask"],
            torch.tensor([
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
            ]),
        )
        valid = result["positional_masks"]["valid_flow_action_positions"]
        assert valid[0].tolist() == [False, False, False, False, False, False]
        assert valid[1].tolist() == [True, True, False, False, False, False]
        assert valid[2].tolist() == [False, True, True, True, False, False]

    def test_build_wallx_masks_uses_attention_mask_for_padding_positions(self):
        import torch

        class _Tok:
            pad_token_id = 2
            eos_token_id = 2

            def convert_tokens_to_ids(self, token):
                if token == "<|action|>":
                    return 99
                return None

        proc = self.WallxEpilogueProcessor(params={})
        proc.tokenizer = _Tok()
        batch = {
            "input_ids": torch.tensor([[10, 2, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0, 0]]),
        }

        result = proc._build_wallx_masks(batch)

        assert result["positional_masks"]["padding_positions"].tolist() == [
            [False, False, True, True]
        ]


# ===========================================================================
# TestSmartResizeStandalone
# ===========================================================================

class TestSmartResizeStandalone:
    """Edge-case tests for the standalone smart_resize function."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torchvision")
        from x2robot_dataset_v2.processors.vision import smart_resize
        self.smart_resize = smart_resize

    def test_zero_height_returns_factor(self):
        h, w = self.smart_resize(0, 100, factor=28)
        assert h == 28

    def test_zero_width_returns_factor(self):
        h, w = self.smart_resize(100, 0, factor=28)
        assert w == 28

    def test_both_zero_returns_factor_factor(self):
        h, w = self.smart_resize(0, 0, factor=28)
        assert h == 28
        assert w == 28

    def test_square_image_both_multiples(self):
        h, w = self.smart_resize(224, 224, factor=28)
        assert h == 224
        assert w == 224
        assert h % 28 == 0
        assert w % 28 == 0

    def test_non_multiple_rounds_to_nearest(self):
        h, w = self.smart_resize(230, 230, factor=28)
        assert h % 28 == 0
        assert w % 28 == 0


# ===========================================================================
# TestEpilogueOutputFilter
# ===========================================================================


class _DummyEpilogue:
    """Module-level placeholder so dynamic registration below has somewhere
    to anchor; the real class is built inside the fixture to keep the test
    isolated from import-time registry mutations."""


class TestEpilogueOutputFilter:
    """Verify the ``output_keys`` whitelist mechanism on EpilogueProcessor."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue.base import (
            EpilogueProcessor,
        )

        # Anonymous concrete subclass with a fixed default output set,
        # bypassing the registry so we don't pollute it across tests.
        class _Probe(EpilogueProcessor):
            _default_output_keys = frozenset({"input_ids", "labels", "pixel_values"})

            def _process_batch_impl(self, batch):
                return batch

        self._Probe = _Probe

    def _make_batch(self):
        return {
            "input_ids": "ids",
            "labels": "lbl",
            "pixel_values": "px",
            "prefix_text": ["hi"],         # should be filtered when filter is on
            "image_observations": ["img"],  # should be filtered when filter is on
            "uid": ["a"],                   # metadata always preserved
            "uids": ["a"],                  # metadata always preserved
            "dataset_names": ["d"],         # metadata always preserved
            "frame": [0],                   # metadata always preserved
            "_source_type": "action",       # lightweight internal key preserved
            "_config": {"large": "runtime context"},
            "_episode": object(),
            "_decoder": object(),
            "_window_strategy": object(),
            "_rng": object(),
            "_cam_mapping": {"cam": "runtime context"},
        }

    def test_filter_disabled_by_default(self):
        proc = self._Probe()
        batch = self._make_batch()
        out = proc.process_batch(batch)
        # All original keys remain when output_keys is unset.
        assert "prefix_text" in out
        assert "image_observations" in out

    def test_filter_default_uses_subclass_keys(self):
        proc = self._Probe(params={"output_keys": "default"})
        out = proc.process_batch(self._make_batch())
        # Whitelisted model keys preserved.
        assert {"input_ids", "labels", "pixel_values"}.issubset(out.keys())
        # Non-whitelisted dropped.
        assert "prefix_text" not in out
        assert "image_observations" not in out
        # Metadata keys always preserved.
        assert "uids" in out and "dataset_names" in out and "frame" in out
        # Lightweight internal keys are preserved.
        assert "_source_type" in out
        # Runtime context keys are consumed before epilogue output filtering
        # and should not be returned to the training loop.
        for key in (
            "_config", "_episode", "_decoder",
            "_window_strategy", "_rng", "_cam_mapping",
        ):
            assert key not in out

    def test_filter_custom_list(self):
        proc = self._Probe(params={"output_keys": ["input_ids"]})
        out = proc.process_batch(self._make_batch())
        # Only the explicit whitelist + metadata + internal keep keys remain.
        assert "input_ids" in out
        assert "labels" not in out  # default would have kept this; custom list does not
        assert "pixel_values" not in out
        assert "uids" in out  # metadata still kept
        assert "_source_type" in out
        assert "_config" not in out

    def test_filter_invalid_value_raises(self):
        with pytest.raises(ValueError, match="output_keys"):
            self._Probe(params={"output_keys": 42})

    def test_wallx_default_includes_model_consumed_keys(self):
        from x2robot_dataset_v2.processors.epilogue import WallxEpilogueProcessor
        # Sanity: the wallx default whitelist includes the keys the wall-x
        # forward signatures consume (proprioception/agent_pos_mask are
        # residual sample-level outputs, easy to miss in a hand-rolled list).
        d = WallxEpilogueProcessor._default_output_keys
        assert {
            "input_ids", "attention_mask", "labels",
            "pixel_values", "image_grid_thw",
            "pixel_values_history", "image_grid_thw_history", "history_image_mask",
            "action_chunk", "dof_mask",
            "proprioception", "agent_pos_mask",
            "moe_token_types", "positional_masks", "flow_loss_mask",
        }.issubset(d)

    def test_wallx_output_filter_enabled_by_default(self):
        from x2robot_dataset_v2.processors.epilogue import WallxEpilogueProcessor

        proc = WallxEpilogueProcessor()
        assert proc._effective_output_keys == proc._default_output_keys

        disabled = WallxEpilogueProcessor(params={"output_keys": None})
        assert disabled._effective_output_keys is None


# ===========================================================================
# TestActionProcessorRotationConverter (internal class tested via ActionProcessor)
# ===========================================================================

class TestRotationConverter:
    """Tests for RotationConverter (from rotation.py) and backward-compat alias."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.action.rotation import RotationConverter
        self._RotationConverter = RotationConverter

    def test_euler_to_6d_shape(self):
        euler = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]])
        result = self._RotationConverter.euler_to_6d(euler)
        assert result.shape == (2, 6)

    def test_6d_to_euler_roundtrip(self):
        euler = np.array([[0.1, 0.2, 0.3]])
        r6d = self._RotationConverter.euler_to_6d(euler)
        euler_back = self._RotationConverter.rotation_6d_to_euler(r6d)
        np.testing.assert_allclose(euler, euler_back, atol=1e-6)

    def test_euler_to_quaternion_shape(self):
        euler = np.array([[0.1, 0.2, 0.3]])
        quat = self._RotationConverter.euler_to_quaternion(euler)
        assert quat.shape == (1, 4)

    def test_quaternion_to_euler_roundtrip(self):
        euler = np.array([[0.3, -0.2, 0.5]])
        quat = self._RotationConverter.euler_to_quaternion(euler)
        euler_back = self._RotationConverter.quaternion_to_euler(quat)
        np.testing.assert_allclose(euler, euler_back, atol=1e-6)

    def test_euler_to_axis_angle_roundtrip(self):
        euler = np.array([[0.1, 0.2, 0.3]])
        aa = self._RotationConverter.euler_to_axis_angle(euler)
        euler_back = self._RotationConverter.axis_angle_to_euler(aa)
        np.testing.assert_allclose(euler, euler_back, atol=1e-6)

    def test_convert_same_repr_is_copy(self):
        data = np.array([[0.1, 0.2, 0.3]])
        result = self._RotationConverter.convert(data, "euler", "euler")
        np.testing.assert_array_equal(result, data)
        assert result is not data  # must be a copy

    def test_import_from_rotation_module(self):
        """验证可以直接从 rotation.py 导入 RotationConverter 和 compute_relative_rotation_6d。"""
        from x2robot_dataset_v2.processors.action.rotation import (
            RotationConverter,
            compute_relative_rotation_6d,
        )
        assert RotationConverter is not None
        assert callable(compute_relative_rotation_6d)

    def test_backward_compat_alias(self):
        """验证 action_processor._RotationConverter 仍然是 RotationConverter（同一对象）。"""
        from x2robot_dataset_v2.processors.action import action_processor as _m
        from x2robot_dataset_v2.processors.action.rotation import RotationConverter
        assert _m._RotationConverter is RotationConverter


# ===========================================================================
# TestActionDiscretizer (internal class tested directly)
# ===========================================================================

class TestActionDiscretizer:
    """Tests for the internal _ActionDiscretizer."""

    @pytest.fixture(autouse=True)
    def _import(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.action import action_processor as _m
        self._ActionDiscretizer = _m._ActionDiscretizer

    def test_discretize_roundtrip_uniform(self):
        disc = self._ActionDiscretizer(num_bins=256, low=-1.0, high=1.0, mode="uniform")
        values = np.linspace(-1.0, 1.0, 10)
        tokens = disc.discretize(values)
        recovered = disc.undiscretize(tokens)
        # Tolerance due to quantization
        np.testing.assert_allclose(values, recovered, atol=0.01)

    def test_discretize_clamps_out_of_range(self):
        disc = self._ActionDiscretizer(num_bins=256, low=-1.0, high=1.0)
        tokens = disc.discretize(np.array([100.0, -100.0]))
        assert tokens[0] == 255
        assert tokens[1] == 0

    def test_discretize_output_range(self):
        disc = self._ActionDiscretizer(num_bins=64)
        tokens = disc.discretize(np.random.uniform(-1, 1, 100))
        assert tokens.min() >= 0
        assert tokens.max() <= 63

    def test_mu_law_mode_roundtrip(self):
        disc = self._ActionDiscretizer(num_bins=256, low=-1.0, high=1.0, mode="mu_law")
        values = np.array([0.0, 0.1, -0.1, 0.5])
        tokens = disc.discretize(values)
        recovered = disc.undiscretize(tokens)
        np.testing.assert_allclose(values, recovered, atol=0.05)


# ===========================================================================
# TestProcessorClassAttributes -- output_keys, REQUIRED_INPUT_KEYS, etc.
# ===========================================================================

class TestProcessorClassAttributes:
    """Verify class-level key declarations on processor base classes."""

    def test_action_processor_output_keys(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.action import ActionProcessor

        proc = ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
        )
        assert isinstance(proc.output_keys, frozenset)
        # Must contain the core keys
        for key in ("action", "unnorm_action", "obs", "proprioception"):
            assert key in proc.output_keys, (
                f"{key!r} not in ActionProcessor.output_keys"
            )

    def test_action_processor_output_keys_with_flow(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.action import ActionProcessor

        proc = ActionProcessor(
            predict_action_keys=["joint_pos"],
            obs_action_keys=["joint_pos"],
            action_horizon_ar=4,
        )
        assert "action_ar" in proc.output_keys

    def test_vision_processor_output_keys(self):
        from x2robot_dataset_v2.processors.vision import VisionProcessor

        proc = VisionProcessor()
        assert isinstance(proc.output_keys, frozenset)
        assert "image_observations" in proc.output_keys
        # Multi-frame keys are always included
        for key in ("image_observations", "image_future", "image_sequence"):
            assert key in proc.output_keys

    def test_base_vision_processor_inherits_processor(self):
        from x2robot_dataset_v2.processors.base import Processor
        from x2robot_dataset_v2.processors.vision import BaseVisionProcessor

        assert issubclass(BaseVisionProcessor, Processor)

    def test_text_processor_output_keys(self):
        from x2robot_dataset_v2.processors.text import TextProcessor

        proc = TextProcessor()
        assert isinstance(proc.output_keys, frozenset)
        assert "instruction_text" in proc.output_keys

    def test_vla_epilogue_required_input_keys(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue import VLAEpilogueProcessor

        proc = VLAEpilogueProcessor()
        assert isinstance(proc.REQUIRED_INPUT_KEYS, frozenset)
        for key in ("prefix_text", "image_observations", "action", "proprioception", "dataset_name"):
            assert key in proc.REQUIRED_INPUT_KEYS, (
                f"{key!r} not in VLAEpilogueProcessor.REQUIRED_INPUT_KEYS"
            )

    def test_vla_epilogue_output_keys_include_memory_vision_fields(self):
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue import VLAEpilogueProcessor

        proc = VLAEpilogueProcessor()
        assert {"pixel_values", "image_grid_thw"}.issubset(proc.output_keys)
        assert {
            "pixel_values_history",
            "image_grid_thw_history",
            "history_image_mask",
        }.issubset(proc.output_keys)

    def test_epilogue_validate_inputs_raises_on_missing_keys(self):
        """validate_inputs raises ValueError when required keys are absent."""
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue import VLAEpilogueProcessor

        proc = VLAEpilogueProcessor()
        incomplete_batch = {"prefix_text": ["hello"]}  # missing many required keys
        with pytest.raises(ValueError, match="requires keys"):
            proc.validate_inputs(frozenset(incomplete_batch.keys()))

    def test_epilogue_validate_inputs_passes_with_all_keys(self):
        """validate_inputs does not raise when all required keys are present."""
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue import VLAEpilogueProcessor

        proc = VLAEpilogueProcessor()
        batch = {k: "dummy" for k in proc.REQUIRED_INPUT_KEYS}
        # Should not raise
        proc.validate_inputs(frozenset(batch.keys()))

    def test_base_epilogue_validate_inputs_empty_required(self):
        """VGEpilogueProcessor validate_inputs works with all required keys."""
        pytest.importorskip("torch")
        from x2robot_dataset_v2.processors.epilogue import VGEpilogueProcessor

        proc = VGEpilogueProcessor()
        # VGEpilogueProcessor has its own REQUIRED_INPUT_KEYS -- test validate_inputs
        # with all required keys present
        batch = {k: "dummy" for k in proc.REQUIRED_INPUT_KEYS}
        proc.validate_inputs(frozenset(batch.keys()))  # should not raise


# ===========================================================================
# TestNormalizerModule
# ===========================================================================

class TestNormalizerModule:
    """Tests for the normalizer module: build_action_normalizer, all concrete
    normalizer classes, register_normalizer, and the _ActionNormalizer alias.

    No real stats files are needed -- all tests use a temporary JSON file.
    """

    # ------------------------------------------------------------------
    # Shared stats JSON structure
    # {dataset_type: {action_key: {stat_key: [val, ...], ...}}}
    # ------------------------------------------------------------------
    STATS = {
        "dataset_type": {
            "action_key": {
                "q001":  [0.0, 0.0],
                "delta": [2.0, 2.0],
                "mean":  [0.0, 0.0],
                "std":   [1.0, 1.0],
            }
        }
    }

    @pytest.fixture()
    def stats_file(self, tmp_path):
        """Write STATS to a temporary JSON file and return its path."""
        p = tmp_path / "stats.json"
        p.write_text(json.dumps(self.STATS))
        return str(p)

    @pytest.fixture(autouse=True)
    def _import(self):
        from x2robot_dataset_v2.common.normalizer import (
            ActionNormalizerBase,
            MinMaxNormalizer,
            ZScoreNormalizer,
            NoneNormalizer,
            build_action_normalizer,
            register_normalizer,
            _ActionNormalizer,
        )
        self.ActionNormalizerBase = ActionNormalizerBase
        self.MinMaxNormalizer = MinMaxNormalizer
        self.ZScoreNormalizer = ZScoreNormalizer
        self.NoneNormalizer = NoneNormalizer
        self.build_action_normalizer = build_action_normalizer
        self.register_normalizer = register_normalizer
        self._ActionNormalizer = _ActionNormalizer

    # ------------------------------------------------------------------
    # 1. build_action_normalizer -- default type (min_max)
    # ------------------------------------------------------------------

    def test_build_min_max_default(self, stats_file):
        """Omitting 'type' defaults to MinMaxNormalizer."""
        norm = self.build_action_normalizer({
            "stats_file": stats_file,
            "min_key": "q001",
            "delta_key": "delta",
        })
        assert isinstance(norm, self.MinMaxNormalizer)

    # ------------------------------------------------------------------
    # 2. build_action_normalizer -- explicit type: min_max
    # ------------------------------------------------------------------

    def test_build_min_max_explicit(self, stats_file):
        """Explicit type='min_max' also yields MinMaxNormalizer."""
        norm = self.build_action_normalizer({
            "type": "min_max",
            "stats_file": stats_file,
            "min_key": "q001",
            "delta_key": "delta",
        })
        assert isinstance(norm, self.MinMaxNormalizer)

    # ------------------------------------------------------------------
    # 3. MinMaxNormalizer -- normalize / unnormalize round-trip
    # ------------------------------------------------------------------

    def test_min_max_normalize_unnormalize_roundtrip(self, stats_file):
        """MinMaxNormalizer: normalize then unnormalize recovers the original."""
        norm = self.MinMaxNormalizer(
            stats_file=stats_file,
            min_key="q001",
            delta_key="delta",
        )
        # With min=[0,0] and delta=[2,2]:
        #   normalized = (x - 0) / 2 * 2 - 1 = x - 1
        #   unnorm = (y + 1) / 2 * 2 + 0 = y + 1
        raw = np.array([1.0, 1.0])  # after norm -> [0.0, 0.0]; after unnorm -> [1.0, 1.0]
        normalized = norm.normalize(raw, ["action_key"], "dataset_type")
        recovered = norm.unnormalize(normalized, ["action_key"], "dataset_type")
        np.testing.assert_allclose(recovered, raw, atol=1e-6)

    # ------------------------------------------------------------------
    # 4. ZScoreNormalizer -- build + round-trip
    # ------------------------------------------------------------------

    def test_build_z_score(self, stats_file):
        """type='z_score' yields ZScoreNormalizer."""
        norm = self.build_action_normalizer({
            "type": "z_score",
            "stats_file": stats_file,
            "mean_key": "mean",
            "std_key": "std",
        })
        assert isinstance(norm, self.ZScoreNormalizer)

    def test_z_score_normalize_unnormalize_roundtrip(self, stats_file):
        """ZScoreNormalizer: normalize then unnormalize recovers the original."""
        norm = self.ZScoreNormalizer(
            stats_file=stats_file,
            mean_key="mean",
            std_key="std",
        )
        # With mean=[0,0] and std=[1,1]:
        #   normalized = (x - 0) / 1 = x
        #   unnorm = x * 1 + 0 = x
        raw = np.array([2.5, -1.3])
        normalized = norm.normalize(raw, ["action_key"], "dataset_type")
        recovered = norm.unnormalize(normalized, ["action_key"], "dataset_type")
        np.testing.assert_allclose(recovered, raw, atol=1e-6)

    # ------------------------------------------------------------------
    # 5. NoneNormalizer -- passthrough
    # ------------------------------------------------------------------

    def test_build_none(self):
        """type='none' yields NoneNormalizer and passes data unchanged."""
        norm = self.build_action_normalizer({"type": "none"})
        assert isinstance(norm, self.NoneNormalizer)

    def test_none_normalizer_is_passthrough(self):
        """NoneNormalizer.normalize and .unnormalize return the input unchanged."""
        norm = self.NoneNormalizer()
        data = np.array([1.0, 2.0, 3.0])
        assert norm.normalize(data, [], "any") is data
        assert norm.unnormalize(data, [], "any") is data

    # ------------------------------------------------------------------
    # 6. Unknown type raises KeyError
    # ------------------------------------------------------------------

    def test_unknown_type_raises(self):
        """build_action_normalizer raises KeyError for an unregistered type."""
        with pytest.raises(KeyError, match="Unknown normalizer type"):
            self.build_action_normalizer({"type": "nonexistent_xyz"})

    # ------------------------------------------------------------------
    # 7. register_normalizer -- custom normalizer is usable after registration
    # ------------------------------------------------------------------

    def test_register_normalizer(self, stats_file):
        """A custom normalizer registered with register_normalizer is buildable."""
        # Use a unique name to avoid polluting other tests
        custom_name = "_test_custom_norm_abc"

        class _ScaleNormalizer(self.ActionNormalizerBase):
            def __init__(self, scale: float = 1.0, **kwargs):
                self.scale = scale

            def normalize(self, data, action_keys, dataset_type):
                return data * self.scale

            def unnormalize(self, data, action_keys, dataset_type):
                return data / self.scale

        self.register_normalizer(custom_name, _ScaleNormalizer)
        norm = self.build_action_normalizer({"type": custom_name, "scale": 2.0})
        assert isinstance(norm, _ScaleNormalizer)
        raw = np.array([1.0, 2.0])
        np.testing.assert_allclose(norm.normalize(raw, [], "any"), [2.0, 4.0])
        np.testing.assert_allclose(norm.unnormalize(norm.normalize(raw, [], "any"), [], "any"), raw)

    # ------------------------------------------------------------------
    # 8. _ActionNormalizer backward-compat alias
    # ------------------------------------------------------------------

    def test_backward_compat_alias(self, stats_file):
        """_ActionNormalizer imported from action_processor is MinMaxNormalizer."""
        from x2robot_dataset_v2.processors.action.action_processor import (
            _ActionNormalizer as alias_from_ap,
        )
        assert alias_from_ap is self.MinMaxNormalizer
        # Also verify it is instantiable
        norm = alias_from_ap(
            stats_file=stats_file,
            min_key="q001",
            delta_key="delta",
        )
        assert isinstance(norm, self.MinMaxNormalizer)


# ===========================================================================
# TestEpisodeCache
# ===========================================================================


class TestEpisodeCache:
    """Tests for EpisodeCache (cache.py)."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from x2robot_dataset_v2.cache import EpisodeCache
        self.EpisodeCache = EpisodeCache

    def _make_episodes(self, n: int = 2) -> list:
        from x2robot_dataset_v2.common.episode import Episode
        return [
            Episode(
                path=f"/data/ep{i}",
                num_frames=10 + i,
                st_frame=0,
                ed_frame=10 + i,
                length=10 + i,
                episode_type="domain_x",
                task_name="others",
            )
            for i in range(n)
        ]

    def test_save_and_load_roundtrip(self, tmp_path):
        """Saving and loading episodes produces identical lists."""
        cache = self.EpisodeCache(cache_dir=str(tmp_path))
        train_eps = self._make_episodes(3)
        val_eps = self._make_episodes(1)
        key = cache.compute_key("/data/topic", [], 0.95)
        cache.save(key, train_eps, val_eps)
        loaded = cache.load(key)
        assert loaded is not None
        loaded_train, loaded_val = loaded
        assert len(loaded_train) == 3
        assert len(loaded_val) == 1
        for orig, restored in zip(train_eps, loaded_train):
            assert orig.path == restored.path
            assert orig.num_frames == restored.num_frames

    def test_save_uses_pid_tmp_file(self, tmp_path):
        """save() writes via a .tmp.<pid> sibling before renaming."""
        import threading

        cache = self.EpisodeCache(cache_dir=str(tmp_path))
        train_eps = self._make_episodes(2)
        val_eps = self._make_episodes(1)
        key = cache.compute_key("/data/topic_pid", [], 0.95)

        pid = os.getpid()
        expected_final = os.path.join(str(tmp_path), f"{key}.json.gz")
        expected_tmp = expected_final + f".tmp.{pid}"

        # Patch gzip.open so we can inspect the tmp path used
        seen_paths: list = []
        import gzip as _gzip
        original_open = _gzip.open

        def capturing_open(path, *args, **kwargs):
            seen_paths.append(path)
            return original_open(path, *args, **kwargs)

        import unittest.mock as _mock
        with _mock.patch("x2robot_dataset_v2.cache.gzip.open", side_effect=capturing_open):
            cache.save(key, train_eps, val_eps)

        # The first path opened should be the tmp file with PID suffix
        assert len(seen_paths) >= 1
        assert seen_paths[0] == expected_tmp
        # After save() completes, only the final file should exist
        assert os.path.exists(expected_final)
        assert not os.path.exists(expected_tmp)

    def test_load_returns_none_on_cache_miss(self, tmp_path):
        """Loading a key that was never saved returns None."""
        cache = self.EpisodeCache(cache_dir=str(tmp_path))
        result = cache.load("nonexistent_key_abc123")
        assert result is None

    def test_rebuild_flag_forces_miss(self, tmp_path):
        """When rebuild=True, load always returns None even if the file exists."""
        cache = self.EpisodeCache(cache_dir=str(tmp_path), rebuild=False)
        train_eps = self._make_episodes(1)
        key = cache.compute_key("/data/topic_rebuild", [], 0.95)
        cache.save(key, train_eps, [])
        # Sanity: normal load succeeds
        assert cache.load(key) is not None
        # With rebuild=True, same key is always a miss
        rebuild_cache = self.EpisodeCache(cache_dir=str(tmp_path), rebuild=True)
        assert rebuild_cache.load(key) is None

    def test_compute_key_deterministic(self):
        """compute_key returns the same hash for identical inputs."""
        k1 = self.EpisodeCache.compute_key("/data/topic", [], 0.95)
        k2 = self.EpisodeCache.compute_key("/data/topic", [], 0.95)
        assert k1 == k2

    def test_compute_key_differs_on_different_inputs(self):
        """Different topic paths produce different keys."""
        k1 = self.EpisodeCache.compute_key("/data/topic_a", [], 0.95)
        k2 = self.EpisodeCache.compute_key("/data/topic_b", [], 0.95)
        assert k1 != k2


# ===========================================================================
# TestNormalizerKeyDims
# ===========================================================================


class TestNormalizerKeyDims:
    """Test that key_dims is used as authoritative fallback in normalizers."""

    def test_min_max_normalizer_uses_key_dims_when_key_missing(self, tmp_path):
        """When key is absent from stats, key_dims provides authoritative dim."""
        import json
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        # Stats only has "known_key"
        stats = {
            "domain_x": {
                "known_key": {"q001": [-1.0] * 3, "delta_001": [2.0] * 3}
            }
        }
        stats_file = tmp_path / "stats.json"
        stats_file.write_text(json.dumps(stats))

        normalizer = build_action_normalizer(
            {"stats_file": str(stats_file), "min_key": "q001", "delta_key": "delta_001"},
            key_dims={"known_key": 3, "missing_key": 6},
        )

        # Concatenated vector: 3 (known_key) + 6 (missing_key) = 9 dims
        data = np.zeros((1, 9))
        result = normalizer.normalize(data, ["known_key", "missing_key"], "domain_x")
        assert result.shape == (1, 9), f"Expected (1, 9), got {result.shape}"

    def test_min_max_normalizer_without_key_dims_falls_back_to_dim1(self, tmp_path):
        """Without key_dims, missing key defaults to dim=1 (old behavior)."""
        import json
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        stats = {"domain_x": {}}  # empty
        stats_file = tmp_path / "stats.json"
        stats_file.write_text(json.dumps(stats))

        normalizer = build_action_normalizer(
            {"stats_file": str(stats_file), "min_key": "q001", "delta_key": "delta_001"},
        )
        # No key_dims -> missing_key gets dim=1
        data = np.zeros((1, 2))  # 2 keys x dim=1
        result = normalizer.normalize(data, ["key_a", "key_b"], "domain_x")
        assert result.shape == (1, 2)

    def test_min_max_normalizer_master_falls_back_to_follow_stats(self, tmp_path):
        """master_* key missing from stats silently reuses follow_* stats."""
        import json
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        # Only follow_* entry exists, as in stats collected without master streams.
        stats = {
            "domain_x": {
                "follow_left_gripper": {"q001": [-0.5], "delta_001": [1.0]},
            }
        }
        stats_file = tmp_path / "stats.json"
        stats_file.write_text(json.dumps(stats))

        normalizer = build_action_normalizer(
            {"stats_file": str(stats_file), "min_key": "q001", "delta_key": "delta_001"},
        )

        # Request the master_* key: should silently resolve to follow_* stats,
        # not fall through to the default (-1, 1) range.
        data = np.array([[0.0]])  # mid-point of [-0.5, 0.5]
        result = normalizer.normalize(data, ["master_left_gripper"], "domain_x")
        # With min=-0.5, delta=1.0: (0 - (-0.5)) / 1.0 * 2 - 1 = 0.0
        assert np.allclose(result, 0.0), f"expected 0.0 (follow fallback), got {result}"

        # Without the fallback, default_range=(-1, 1) (min=-1, delta=2) would
        # give (0 - (-1)) / 2 * 2 - 1 = 0.0 too — so add a point that disambiguates.
        data2 = np.array([[0.5]])
        result2 = normalizer.normalize(data2, ["master_left_gripper"], "domain_x")
        # follow_ stats: (0.5 - (-0.5)) / 1.0 * 2 - 1 = 1.0
        # default:      (0.5 - (-1.0)) / 2.0 * 2 - 1 = 0.5
        assert np.allclose(result2, 1.0), (
            f"fallback should use follow_left_gripper stats (expected 1.0), got {result2}"
        )

    def test_min_max_normalizer_master_fallback_skipped_when_follow_missing(
        self, tmp_path
    ):
        """If neither master_* nor follow_* exist, default_range is still used."""
        import json
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        stats = {"domain_x": {}}  # no master_*, no follow_*
        stats_file = tmp_path / "stats.json"
        stats_file.write_text(json.dumps(stats))

        normalizer = build_action_normalizer(
            {"stats_file": str(stats_file), "min_key": "q001", "delta_key": "delta_001"},
            key_dims={"master_left_gripper": 1},
        )
        # With default_range=(-1, 1), input 0.0 maps to 0.0.
        data = np.array([[0.0]])
        result = normalizer.normalize(data, ["master_left_gripper"], "domain_x")
        assert result.shape == (1, 1)


class TestActionKeysHelper:
    """build_present_mask: shared helper for A/B distinction."""

    def test_all_present(self):
        from x2robot_dataset_v2.common.action_keys import build_present_mask
        assert build_present_mask(["a", "b"], {"a": 1, "b": 2}) == [True, True]

    def test_some_missing(self):
        from x2robot_dataset_v2.common.action_keys import build_present_mask
        assert build_present_mask(["a", "b", "c"], {"a": 1, "c": 3}) == [True, False, True]

    def test_empty_action_data(self):
        from x2robot_dataset_v2.common.action_keys import build_present_mask
        assert build_present_mask(["x", "y"], {}) == [False, False]

    def test_empty_keys(self):
        from x2robot_dataset_v2.common.action_keys import build_present_mask
        assert build_present_mask([], {"a": 1}) == []


class TestNormalizerStatsCoverage:
    """key_present_mask threading: A (padded) silent, B (real-data) warn/raise.

    Scenario A — padded:  key absent from action_data, NaN-filled by caller.
                          mask=False; missing stats are silently allowed.
    Scenario B — real:    key has real raw data (mapped or direct).
                          mask=True; missing stats warn (default) or raise (strict).
    """

    @pytest.fixture()
    def stats_file_partial(self, tmp_path):
        """Stats has 'present_key' but lacks 'absent_key' for 'ds_partial'."""
        import json
        stats = {
            "ds_partial": {
                "present_key": {"q001": [-1.0] * 3, "delta_001": [2.0] * 3},
                # 'absent_key' deliberately missing
            },
            "ds_full": {
                "present_key": {"q001": [-1.0] * 3, "delta_001": [2.0] * 3},
                "absent_key":  {"q001": [-1.0] * 6, "delta_001": [2.0] * 6},
            },
        }
        p = tmp_path / "stats.json"
        p.write_text(json.dumps(stats))
        return str(p)

    def _make_normalizer(self, stats_file, strict_stats=False):
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer
        return build_action_normalizer(
            {
                "stats_file": stats_file,
                "min_key": "q001",
                "delta_key": "delta_001",
                "strict_stats": strict_stats,
            },
            key_dims={"present_key": 3, "absent_key": 6},
        )

    # --- A scenario: missing stats, mask says padded → silent ---

    def test_a_scenario_padded_key_silent_default(self, stats_file_partial, caplog):
        """B-like config but mask=False marks the absent_key as padded → no warn."""
        norm = self._make_normalizer(stats_file_partial, strict_stats=False)
        data = np.zeros((1, 9))
        with caplog.at_level("WARNING"):
            norm.normalize(
                data, ["present_key", "absent_key"], "ds_partial",
                key_present_mask=[True, False],
            )
        assert "Normalizer stats missing" not in caplog.text

    def test_a_scenario_padded_key_silent_strict(self, stats_file_partial):
        """Even with strict_stats=True, padded keys must NOT raise."""
        norm = self._make_normalizer(stats_file_partial, strict_stats=True)
        data = np.zeros((1, 9))
        # No raise expected.
        norm.normalize(
            data, ["present_key", "absent_key"], "ds_partial",
            key_present_mask=[True, False],
        )

    # --- B scenario: missing stats, mask says real → warn/raise ---

    def test_b_scenario_real_data_warns_default(self, stats_file_partial, caplog):
        """Default (strict_stats=False): real-data + missing stats → WARNING."""
        norm = self._make_normalizer(stats_file_partial, strict_stats=False)
        data = np.zeros((1, 9))
        with caplog.at_level("WARNING"):
            norm.normalize(
                data, ["present_key", "absent_key"], "ds_partial",
                key_present_mask=[True, True],
            )
        assert "Normalizer stats missing on REAL" in caplog.text
        assert "absent_key" in caplog.text

    def test_b_scenario_real_data_raises_strict(self, stats_file_partial):
        """strict_stats=True: real-data + missing stats → KeyError."""
        norm = self._make_normalizer(stats_file_partial, strict_stats=True)
        data = np.zeros((1, 9))
        with pytest.raises(KeyError, match="absent_key"):
            norm.normalize(
                data, ["present_key", "absent_key"], "ds_partial",
                key_present_mask=[True, True],
            )

    # --- Mask is optional: legacy callers unaffected ---

    def test_no_mask_skips_validation(self, stats_file_partial, caplog):
        """When key_present_mask is None, no validation runs (legacy path)."""
        norm = self._make_normalizer(stats_file_partial, strict_stats=True)
        data = np.zeros((1, 9))
        with caplog.at_level("WARNING"):
            norm.normalize(data, ["present_key", "absent_key"], "ds_partial")
        # No warning, no raise.
        assert "Normalizer stats missing" not in caplog.text

    # --- Validation cache: identical (ds_type, keys, mask) checked once ---

    def test_validation_is_cached(self, stats_file_partial, caplog):
        """Repeated normalize calls only emit warning on the first hit."""
        norm = self._make_normalizer(stats_file_partial, strict_stats=False)
        data = np.zeros((1, 9))
        with caplog.at_level("WARNING"):
            for _ in range(5):
                norm.normalize(
                    data, ["present_key", "absent_key"], "ds_partial",
                    key_present_mask=[True, True],
                )
        # Single warning for the same (ds, keys, mask) tuple.
        assert caplog.text.count("Normalizer stats missing on REAL") == 1

    # --- Full coverage: no warn/raise even with strict ---

    def test_full_coverage_strict_no_raise(self, stats_file_partial):
        """ds_full has all keys → strict mode does not raise."""
        norm = self._make_normalizer(stats_file_partial, strict_stats=True)
        data = np.zeros((1, 9))
        norm.normalize(
            data, ["present_key", "absent_key"], "ds_full",
            key_present_mask=[True, True],
        )

    def test_master_fallback_counts_as_strict_coverage(self, tmp_path):
        """strict_stats must honor the same master_ -> follow_ fallback as normalize."""
        import json
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        stats = {
            "ds": {
                "follow_left_gripper": {
                    "q001": [-1.0],
                    "delta_001": [2.0],
                },
            }
        }
        p = tmp_path / "stats.json"
        p.write_text(json.dumps(stats))
        norm = build_action_normalizer(
            {
                "stats_file": str(p),
                "min_key": "q001",
                "delta_key": "delta_001",
                "strict_stats": True,
            },
            key_dims={"master_left_gripper": 1},
        )

        out = norm.normalize(
            np.zeros((1, 1)),
            ["master_left_gripper"],
            "ds",
            key_present_mask=[True],
        )

        np.testing.assert_allclose(out, [[0.0]])

    # --- skip_dataset_types still bypasses validation ---

    def test_skip_dataset_types_bypasses_validation(self, stats_file_partial):
        """Dataset types in skip_dataset_types are not validated."""
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer
        norm = build_action_normalizer(
            {
                "stats_file": stats_file_partial,
                "min_key": "q001",
                "delta_key": "delta_001",
                "strict_stats": True,
                "skip_dataset_types": ["ds_partial"],
            },
            key_dims={"present_key": 3, "absent_key": 6},
        )
        data = np.zeros((1, 9))
        # No raise: skip path returns data unchanged.
        out = norm.normalize(
            data, ["present_key", "absent_key"], "ds_partial",
            key_present_mask=[True, True],
        )
        assert out.shape == data.shape

    # --- ZScore parity ---

    def test_zscore_strict_raises_on_real_data(self, tmp_path):
        import json
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer
        stats = {"ds": {"k1": {"mean": [0.0] * 3, "std": [1.0] * 3}}}
        p = tmp_path / "stats.json"
        p.write_text(json.dumps(stats))
        norm = build_action_normalizer(
            {
                "type": "z_score",
                "stats_file": str(p),
                "strict_stats": True,
            },
            key_dims={"k1": 3, "k2": 2},
        )
        data = np.zeros((1, 5))
        with pytest.raises(KeyError, match="k2"):
            norm.normalize(data, ["k1", "k2"], "ds", key_present_mask=[True, True])
        # A scenario still silent.
        norm.normalize(data, ["k1", "k2"], "ds", key_present_mask=[True, False])

    # --- ActionProcessor end-to-end: predict & obs masks reach normalizer ---

    def test_action_processor_threads_mask_through(self, stats_file_partial, caplog):
        """End-to-end: process() builds a real episode with one missing key,
        verifies that the missing key triggers no warning (mask=False) but a
        present-but-stat-less key would warn."""
        from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor
        from unittest.mock import MagicMock

        proc = ActionProcessor(
            predict_action_keys={"present_key": 3, "absent_key": 6},
            obs_action_keys={"present_key": 3, "absent_key": 6},
            normalizer_config={
                "stats_file": stats_file_partial,
                "min_key": "q001",
                "delta_key": "delta_001",
                "strict_stats": False,
            },
            action_horizon=2,
            low_dim_obs_horizon=1,
        )

        # Episode whose raw data has present_key only (absent_key is NaN-padded).
        # We patch _load_actions to avoid file IO.
        action_data = {
            "present_key": np.zeros((10, 3)),
            # absent_key NOT present → caller fills NaN → mask=False
        }
        proc._load_actions = MagicMock(return_value=(action_data, action_data))
        episode = MagicMock()
        episode.path = "/fake/ep"
        episode.episode_type = "ds_partial"
        episode.no_static_frames = list(range(10))
        episode.st_frame = 0
        episode.ed_frame = 10

        with caplog.at_level("WARNING"):
            result = proc.process(episode, frame_idx=0, local_idx=0)

        # No warning: absent_key is NaN-padded (A scenario).
        assert "Normalizer stats missing" not in caplog.text
        # action shape: horizon=2, dim=9
        assert result["action"].shape == (2, 9)


# ===========================================================================
# TestHandJointMaps  (canonical human-22 schema + per-vendor scatter tables)
# ===========================================================================
class TestHandJointMaps:
    """Unit tests for processors/action/hand_joint_maps.py (no torch needed)."""

    def _mod(self):
        from x2robot_dataset_v2.processors.action import hand_joint_maps as hjm
        return hjm

    def test_canonical_is_22(self):
        hjm = self._mod()
        assert hjm.HUMAN_HAND_DOF == 22
        assert len(hjm.CANONICAL_JOINTS) == 22
        assert hjm.CANONICAL_JOINTS[0] == "thumb_cmc_abduction"
        assert hjm.CANONICAL_JOINTS[21] == "pinky_cmc_flexion"

    def test_default_tables_validate(self):
        hjm = self._mod()
        hjm.validate_remaps()  # must not raise; public default may be empty

    def test_get_remap_unknown_returns_none(self):
        hjm = self._mod()
        assert hjm.get_remap(None) is None
        assert hjm.get_remap("nope") is None

    def test_validate_catches_wrong_length(self, monkeypatch):
        hjm = self._mod()
        monkeypatch.setitem(hjm.HAND_REMAPS, "bad",
                            {"raw_dof": 3, "canon_to_raw": [0, 1, 2]})  # len 3 != 22
        with pytest.raises(ValueError):
            hjm.validate_remaps()

    def test_validate_catches_out_of_range(self, monkeypatch):
        hjm = self._mod()
        c2r = [0, 1, 5] + [None] * 19   # 5 >= raw_dof(3)
        monkeypatch.setitem(hjm.HAND_REMAPS, "bad",
                            {"raw_dof": 3, "canon_to_raw": c2r})
        with pytest.raises(ValueError):
            hjm.validate_remaps()

    def test_validate_catches_duplicate_raw_index(self, monkeypatch):
        hjm = self._mod()
        c2r = [0, 0, None] + [None] * 19   # raw 0 mapped twice
        monkeypatch.setitem(hjm.HAND_REMAPS, "bad",
                            {"raw_dof": 3, "canon_to_raw": c2r})
        with pytest.raises(ValueError):
            hjm.validate_remaps()
