"""Scene-change filter (StaticFrameFilter.slice + EventClipFilter drop).

Validates the v1 ``remove_scene_changes`` port:
  - scene_change columns built from action_keys offset walk + scene_change_dims;
  - scene-change frames = frames whose diff exceeds threshold on a scene column;
  - StaticFrameFilter.slice stamps no_static_frames + scene_change_frames;
  - EventClipFilter.slice drops events overlapping a scene-change frame.
"""

import json
import os
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.static_frame_filter import StaticFrameFilter
from x2robot_dataset_v2.filters.event_clip_filter import EventClipFilter


def _write_episode(tmp_path, frames):
    """frames: list of {key: list/scalar}. Writes <ep>/<ep>.json in v1 format."""
    ep = tmp_path / "ep0"
    ep.mkdir()
    with open(ep / "ep0.json", "w") as f:
        json.dump({"total": len(frames), "data": frames}, f)
    return Episode(
        path=str(ep), num_frames=len(frames), st_frame=0, ed_frame=len(frames),
        length=len(frames), episode_type="domain_x",
    )


def _build_frames(n, jump_frame, jump_col_key, jump_dim, dim_map):
    """Build n frames; all columns constant (0.0) except a single step jump on
    (jump_col_key, jump_dim) at jump_frame. Constant columns min-max to 0 diff;
    the jump column steps 0->1 after normalization, isolating the scene change."""
    frames = []
    for i in range(n):
        rec = {}
        for k, d in dim_map.items():
            vals = [0.0] * d
            if k == jump_col_key and i >= jump_frame:
                vals[jump_dim] = 100.0  # large post-jump value on one column
            rec[k] = vals if d > 1 else vals[0]
        frames.append(rec)
    return frames


class TestSceneChangeColumns:
    def test_offset_walk_selects_right_columns(self):
        # action_keys concatenated: a(3) b(2) c(4) -> offsets a@0 b@3 c@5
        f = StaticFrameFilter(
            normalize_mode="keyed_minmax",
            action_keys={"a": 3, "b": 2, "c": 4},
            scene_change_dims={"b": [0, 1], "c": [1, 2, 3]},
        )
        action_data = {
            "a": np.zeros((5, 3)), "b": np.zeros((5, 2)), "c": np.zeros((5, 4)),
        }
        cols = f._maybe_build_scene_cols(action_data)
        # b dims [0,1] -> 3,4 ; c dims [1,2,3] -> 6,7,8
        assert cols.tolist() == [3, 4, 6, 7, 8]

    def test_absent_key_produces_no_columns(self):
        # scene_change_dims referencing a key NOT in action_keys -> no columns
        # (v1 parity: those events never drop). This is the action-config case.
        f = StaticFrameFilter(
            normalize_mode="keyed_minmax",
            action_keys={"a": 3, "b": 2},
            scene_change_dims={"velocity_decomposed": [1, 2], "torso": [0, 1]},
        )
        cols = f._maybe_build_scene_cols({"a": np.zeros((5, 3)), "b": np.zeros((5, 2))})
        assert cols is None

    def test_absent_key_warns_at_construction(self, caplog):
        with caplog.at_level("WARNING", logger="x2robot_dataset_v2.filters.static_frame_filter"):
            StaticFrameFilter(
                normalize_mode="keyed_minmax",
                action_keys={"a": 3, "torso": 4},
                scene_change_dims={"torso": [0], "velocity_decomposed": [1]},
            )
        assert "['velocity_decomposed']" in caplog.text

    def test_dim_out_of_range_skipped(self):
        f = StaticFrameFilter(
            normalize_mode="keyed_minmax",
            action_keys={"a": 2},
            scene_change_dims={"a": [0, 1, 5]},  # 5 >= dim 2 -> skipped
        )
        cols = f._maybe_build_scene_cols({"a": np.zeros((3, 2))})
        assert cols.tolist() == [0, 1]


class TestSceneChangeDetection:
    def test_slice_stamps_scene_change_frames(self, tmp_path):
        dim_map = {"arm": 3, "torso": 4}
        # jump on torso dim 1 at frame 5
        frames = _build_frames(12, jump_frame=5, jump_col_key="torso",
                               jump_dim=1, dim_map=dim_map)
        ep = _write_episode(tmp_path, frames)
        f = StaticFrameFilter(
            normalize_mode="keyed_minmax", threshold=0.01, keep_tail_ratio=0.0,
            action_keys=dim_map, scene_change_dims={"torso": [0, 1, 2, 3]},
        )
        out = f.slice(ep)
        assert len(out) == 1
        sub = out[0]
        assert sub.no_static_frames is not None
        assert sub.scene_change_frames is not None
        # v1 samples the action at frame_idx+1, so a data jump at frame 5 is
        # detected as the ACTION at frame 4 -> scene change at frame 4.
        assert sub.scene_change_frames == [4]

    def test_no_scene_dims_leaves_scene_none(self, tmp_path):
        dim_map = {"arm": 3}
        frames = _build_frames(8, jump_frame=99, jump_col_key="none",
                               jump_dim=0, dim_map=dim_map)
        ep = _write_episode(tmp_path, frames)
        f = StaticFrameFilter(normalize_mode="keyed_minmax", action_keys=dim_map)
        sub = f.slice(ep)[0]
        # no scene_change_dims -> scene list empty (not populated)
        assert not sub.scene_change_frames


class TestEventDropsSceneChange:
    def _ep_with_instr(self, tmp_path, events, scene_change_frames):
        ep = tmp_path / "topic" / "ep0"
        ep.mkdir(parents=True)
        with open(ep.parent / "instruction.json", "w") as f:
            json.dump({"ep0": {"distribute": events}}, f)
        return Episode(
            path=str(ep), num_frames=200, st_frame=0, ed_frame=200,
            length=200, episode_type="domain_x",
            no_static_frames=list(range(200)),
            scene_change_frames=scene_change_frames,
        )

    def test_event_overlapping_scene_change_dropped(self, tmp_path):
        events = {
            "0 50": "pick up the red cube",
            "60 120": "place the cube on the plate",  # scene change at 80 -> drop
            "130 190": "push the button firmly",
        }
        ep = self._ep_with_instr(tmp_path, events, scene_change_frames=[80])
        subs = EventClipFilter(min_clip_length=5, skip_interval=2).slice(ep)
        bounds = sorted(tuple(s.event_bounds) for s in subs)
        assert bounds == [(0, 50), (130, 190)]  # middle event dropped

    def test_no_scene_change_keeps_all(self, tmp_path):
        events = {"0 50": "aaa bbb ccc", "60 120": "ddd eee fff"}
        ep = self._ep_with_instr(tmp_path, events, scene_change_frames=[])
        subs = EventClipFilter(min_clip_length=5, skip_interval=2).slice(ep)
        assert len(subs) == 2

    def test_instruction_fallback_dropped_on_scene_change(self, tmp_path):
        # topic instruction.json with only a plain instruction (fallback path)
        ep = tmp_path / "topic2" / "ep0"
        ep.mkdir(parents=True)
        with open(ep.parent / "instruction.json", "w") as f:
            json.dump({"ep0": {"instruction": "fold the towel neatly"}}, f)
        episode = Episode(
            path=str(ep), num_frames=100, st_frame=0, ed_frame=100, length=100,
            episode_type="domain_x", no_static_frames=list(range(100)),
            scene_change_frames=[42],
        )
        subs = EventClipFilter(min_clip_length=5, skip_interval=2).slice(episode)
        assert subs == []


def test_episode_roundtrip_with_scene_change_field():
    ep = Episode(
        path="/x/ep", num_frames=10, st_frame=0, ed_frame=10, length=10,
        episode_type="domain_x", scene_change_frames=[3, 7],
    )
    d = ep.to_dict()
    ep2 = Episode.from_dict(d)
    assert ep2.scene_change_frames == [3, 7]
    # old cache dict without the field still loads (defaults to None)
    d.pop("scene_change_frames")
    assert Episode.from_dict(d).scene_change_frames is None


class TestSceneGuards:
    """Misconfigurations that used to degrade silently now fail fast / warn."""

    SCENE_DIMS = {"follow_right_arm_joint_pos": [0]}

    def test_ratio_mode_with_scene_dims_raises(self):
        with pytest.raises(ValueError, match="mode='strict'"):
            StaticFrameFilter(
                mode="ratio",
                normalize_mode="keyed_minmax",
                action_keys={"follow_right_arm_joint_pos": 7},
                scene_change_dims=self.SCENE_DIMS,
            )

    def test_explicit_slice_precompute_false_with_scene_dims_raises(self):
        with pytest.raises(ValueError, match="slice_precompute"):
            StaticFrameFilter(
                mode="strict",
                normalize_mode="keyed_minmax",
                action_keys={"follow_right_arm_joint_pos": 7},
                scene_change_dims=self.SCENE_DIMS,
                slice_precompute=False,
            )

    def test_strict_mode_with_scene_dims_constructs(self):
        f = StaticFrameFilter(
            mode="strict",
            normalize_mode="keyed_minmax",
            action_keys={"follow_right_arm_joint_pos": 7},
            scene_change_dims=self.SCENE_DIMS,
        )
        assert f.slice_precompute is True  # auto-enabled by scene_change_dims

    def test_chain_warns_when_scene_producer_has_no_event_consumer(self, caplog):
        import logging
        from x2robot_dataset_v2.filters.base_filter import FilterChain

        static = StaticFrameFilter(
            mode="strict",
            normalize_mode="keyed_minmax",
            action_keys={"follow_right_arm_joint_pos": 7},
            scene_change_dims=self.SCENE_DIMS,
        )
        with caplog.at_level(logging.WARNING, logger="x2robot_dataset_v2.filters.base_filter"):
            FilterChain([static])
        assert any("never consumed" in r.message for r in caplog.records)

    def test_chain_silent_when_event_consumer_present(self, caplog):
        import logging
        from x2robot_dataset_v2.filters.base_filter import FilterChain

        static = StaticFrameFilter(
            mode="strict",
            normalize_mode="keyed_minmax",
            action_keys={"follow_right_arm_joint_pos": 7},
            scene_change_dims=self.SCENE_DIMS,
        )
        with caplog.at_level(logging.WARNING, logger="x2robot_dataset_v2.filters.base_filter"):
            FilterChain([static, EventClipFilter()])
        assert not [r for r in caplog.records if "never consumed" in r.message]

    def test_chain_silent_without_scene_dims(self, caplog):
        import logging
        from x2robot_dataset_v2.filters.base_filter import FilterChain

        static = StaticFrameFilter(mode="strict")
        with caplog.at_level(logging.WARNING, logger="x2robot_dataset_v2.filters.base_filter"):
            FilterChain([static])
        assert not [r for r in caplog.records if "never consumed" in r.message]


# NOTE: the former TestEventCatalogCompat guard tests were removed together
# with _validate_event_catalog_compat: the shared catalog now persists
# event_bounds / event_caption_source / end_effector_type (see
# tests/samplers/test_shared_catalog_event_fields.py for the roundtrip).
