"""Tests for WindowStrategy system."""

from __future__ import annotations

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.strategies.window_strategy import (
    STRATEGY_REGISTRY,
    ActionChunkStrategy,
    FixedWindowStrategy,
    WindowStrategy,
    RTCStrategy,
    register_strategy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ep(st: int = 0, ed: int = 100, no_static_frames=None) -> Episode:
    """Create a minimal episode for testing."""
    return Episode(
        path="/test",
        num_frames=len(no_static_frames) if no_static_frames is not None else ed - st,
        st_frame=st,
        ed_frame=ed,
        length=ed,
        episode_type="domain_x",
        cam_mapping={"cam0": "cam0"},
        no_static_frames=no_static_frames,
    )


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------


class TestRegistry:

    def test_builtin_strategies_registered(self):
        assert "fixed_window" in STRATEGY_REGISTRY
        assert "action_chunk" in STRATEGY_REGISTRY
        assert "rtc" in STRATEGY_REGISTRY

    def test_from_config_default(self):
        strategy = WindowStrategy.from_config({})
        assert isinstance(strategy, FixedWindowStrategy)

    def test_from_config_explicit(self):
        strategy = WindowStrategy.from_config({"type": "action_chunk"})
        assert isinstance(strategy, ActionChunkStrategy)

    def test_from_config_unknown_raises(self):
        with pytest.raises(KeyError, match="nonexistent"):
            WindowStrategy.from_config({"type": "nonexistent"})

    def test_register_custom_strategy(self):
        # Use a unique name to avoid polluting other tests
        name = "_test_custom_strategy"

        @register_strategy(name)
        class _CustomStrategy(WindowStrategy):
            def _compute_raw(self, episode, frame_idx, rng=None):
                return [frame_idx]

        assert name in STRATEGY_REGISTRY
        s = WindowStrategy.from_config({"type": name})
        result = s.compute(_ep(), 50)
        assert result["current_index"] == 50

        # Cleanup
        del STRATEGY_REGISTRY[name]

    def test_register_duplicate_raises(self):
        name = "_test_dup"
        STRATEGY_REGISTRY.pop(name, None)

        @register_strategy(name)
        class _A(WindowStrategy):
            def _compute_raw(self, episode, frame_idx, rng=None):
                return [frame_idx]

        with pytest.raises(ValueError, match="already registered"):
            @register_strategy(name)
            class _B(WindowStrategy):
                def _compute_raw(self, episode, frame_idx, rng=None):
                    return [frame_idx]

        del STRATEGY_REGISTRY[name]


# ---------------------------------------------------------------------------
# FixedWindowStrategy tests
# ---------------------------------------------------------------------------


class TestFixedWindow:

    def test_current_only(self):
        s = FixedWindowStrategy()
        result = s.compute(_ep(), 50)
        assert result["current_index"] == 50
        assert len(result["history_indices"]) == 0
        assert len(result["future_indices"]) == 0
        np.testing.assert_array_equal(result["all_indices"], [50])

    def test_vla_typical(self):
        """VLA: history_length=2, history_interval=3, future_length=1"""
        s = FixedWindowStrategy(params={
            "history_length": 2,
            "history_interval": 3,
            "future_length": 1,
        })
        result = s.compute(_ep(), 50)
        # Expected: [50-6, 50-3, 50, 51] = [44, 47, 50, 51]
        np.testing.assert_array_equal(result["all_indices"], [44, 47, 50, 51])
        np.testing.assert_array_equal(result["history_indices"], [44, 47])
        assert result["current_index"] == 50
        np.testing.assert_array_equal(result["future_indices"], [51])

    def test_vg_typical(self):
        """VG: history_length=0, future_length=15"""
        s = FixedWindowStrategy(params={"future_length": 15})
        result = s.compute(_ep(), 50)
        expected = list(range(50, 66))
        np.testing.assert_array_equal(result["all_indices"], expected)
        assert len(result["history_indices"]) == 0
        assert len(result["future_indices"]) == 15

    def test_clamp_history_at_start(self):
        """When anchor is near episode start, history should clamp to st_frame."""
        s = FixedWindowStrategy(params={"history_length": 5, "history_interval": 2})
        ep = _ep(st=10, ed=100)
        result = s.compute(ep, 14)
        # Requests: [14-10, 14-8, 14-6, 14-4, 14-2] = [4, 6, 8, 10, 12]
        # Clamped to st_frame=10: [10, 10, 10, 10, 12]
        hist = result["history_indices"]
        assert all(idx >= 10 for idx in hist)
        assert len(hist) == 5
        assert result["current_index"] == 14

    def test_clamped_history_equal_to_anchor_stays_history(self):
        """Clamped history can equal anchor but should not become current."""
        s = FixedWindowStrategy(params={"history_length": 4, "history_interval": 1})
        ep = _ep(st=0, ed=100)
        result = s.compute(ep, 0)
        np.testing.assert_array_equal(result["all_indices"], [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(result["history_indices"], [0, 0, 0, 0])
        assert result["current_index"] == 0
        assert len(result["future_indices"]) == 0

    def test_clamp_future_at_end(self):
        """When anchor is near episode end, future should clamp to ed_frame-1."""
        s = FixedWindowStrategy(params={"future_length": 10})
        ep = _ep(st=0, ed=50)
        result = s.compute(ep, 45)
        fut = result["future_indices"]
        assert all(idx <= 49 for idx in fut)
        assert len(fut) == 10

    def test_future_interval(self):
        s = FixedWindowStrategy(params={"future_length": 3, "future_interval": 5})
        result = s.compute(_ep(), 20)
        np.testing.assert_array_equal(result["all_indices"], [20, 25, 30, 35])

    def test_compute_flat(self):
        s = FixedWindowStrategy(params={"history_length": 1, "future_length": 1})
        flat = s.compute_flat(_ep(), 50)
        assert flat == [49, 50, 51]

    def test_uses_no_static_sequence_for_history_and_future(self):
        s = FixedWindowStrategy(params={
            "history_length": 2,
            "history_interval": 1,
            "future_length": 2,
            "future_interval": 1,
        })
        ep = _ep(st=0, ed=100, no_static_frames=[10, 20, 30, 40, 50])

        result = s.compute(ep, 30)

        np.testing.assert_array_equal(result["all_indices"], [10, 20, 30, 40, 50])
        np.testing.assert_array_equal(result["history_indices"], [10, 20])
        assert result["current_index"] == 30
        np.testing.assert_array_equal(result["future_indices"], [40, 50])

    def test_no_static_sequence_clamps_at_filtered_boundaries(self):
        s = FixedWindowStrategy(params={
            "history_length": 3,
            "future_length": 3,
        })
        ep = _ep(st=0, ed=100, no_static_frames=[10, 20, 30])

        result = s.compute(ep, 20)

        np.testing.assert_array_equal(result["all_indices"], [10, 10, 10, 20, 30, 30, 30])


# ---------------------------------------------------------------------------
# ActionChunkStrategy tests
# ---------------------------------------------------------------------------


class TestActionChunk:

    def test_basic(self):
        s = ActionChunkStrategy(params={"action_chunk_size": 5})
        result = s.compute(_ep(), 50)
        # 5 history frames: [45, 46, 47, 48, 49] + current [50]
        expected = [45, 46, 47, 48, 49, 50]
        np.testing.assert_array_equal(result["all_indices"], expected)
        assert len(result["history_indices"]) == 5
        assert result["current_index"] == 50

    def test_with_overlap(self):
        s = ActionChunkStrategy(params={"action_chunk_size": 3, "overlap": 2})
        result = s.compute(_ep(), 50)
        # total_history = 3 + 2 = 5 history frames: [45..49] + [50]
        assert len(result["history_indices"]) == 5
        assert result["current_index"] == 50

    def test_with_future(self):
        s = ActionChunkStrategy(params={
            "action_chunk_size": 3,
            "future_length": 2,
            "future_interval": 2,
        })
        result = s.compute(_ep(), 50)
        # History: [47, 48, 49], current: 50, future: [52, 54]
        np.testing.assert_array_equal(result["all_indices"], [47, 48, 49, 50, 52, 54])

    def test_clamp_at_start(self):
        s = ActionChunkStrategy(params={"action_chunk_size": 10})
        ep = _ep(st=5, ed=50)
        result = s.compute(ep, 8)
        hist = result["history_indices"]
        assert all(idx >= 5 for idx in hist)
        assert len(hist) == 10

    def test_uses_no_static_sequence_for_history_and_future(self):
        s = ActionChunkStrategy(params={
            "action_chunk_size": 3,
            "future_length": 2,
            "future_interval": 1,
        })
        ep = _ep(st=0, ed=100, no_static_frames=[0, 5, 10, 15, 20, 30])

        result = s.compute(ep, 15)

        np.testing.assert_array_equal(result["all_indices"], [0, 5, 10, 15, 20, 30])


# ---------------------------------------------------------------------------
# RTCStrategy tests
# ---------------------------------------------------------------------------


class TestRTC:

    def test_basic_shape(self):
        s = RTCStrategy(params={
            "sample_range": 10,
            "history_sample_count": 3,
        })
        result = s.compute(_ep(), 50)
        # Should have <= 3 history + 1 current
        assert len(result["history_indices"]) <= 3
        assert result["current_index"] == 50
        # History should be sorted and within range
        hist = result["history_indices"].tolist()
        assert hist == sorted(hist)
        assert all(40 <= idx < 50 for idx in hist)

    def test_near_start_fewer_samples(self):
        """When pool is smaller than sample_count, take what's available."""
        s = RTCStrategy(params={
            "sample_range": 10,
            "history_sample_count": 5,
        })
        ep = _ep(st=0, ed=100)
        result = s.compute(ep, 2)
        # Only frames 0, 1 available in pool
        assert len(result["history_indices"]) <= 2
        assert result["current_index"] == 2

    def test_at_episode_start(self):
        """Anchor at st_frame => no history possible."""
        s = RTCStrategy(params={"sample_range": 10, "history_sample_count": 3})
        ep = _ep(st=0, ed=100)
        result = s.compute(ep, 0)
        assert len(result["history_indices"]) == 0
        assert result["current_index"] == 0

    def test_with_future(self):
        s = RTCStrategy(params={
            "sample_range": 5,
            "history_sample_count": 2,
            "future_length": 3,
        })
        result = s.compute(_ep(), 50)
        assert len(result["future_indices"]) == 3
        np.testing.assert_array_equal(result["future_indices"], [51, 52, 53])

    def test_stochastic(self):
        """Multiple calls should sometimes produce different results."""
        s = RTCStrategy(params={
            "sample_range": 20,
            "history_sample_count": 3,
        })
        results = set()
        for _ in range(50):
            r = s.compute(_ep(), 50)
            results.add(tuple(r["history_indices"].tolist()))
        # With 20 frames and 3 samples, C(20,3)=1140 possibilities
        assert len(results) > 1

    def test_uses_no_static_sequence_for_pool_and_future(self):
        s = RTCStrategy(params={
            "sample_range": 3,
            "history_sample_count": 5,
            "future_length": 2,
            "future_interval": 1,
        })
        ep = _ep(st=0, ed=100, no_static_frames=[0, 5, 10, 15, 20, 30])

        result = s.compute(ep, 15)

        np.testing.assert_array_equal(result["history_indices"], [0, 5, 10])
        assert result["current_index"] == 15
        np.testing.assert_array_equal(result["future_indices"], [20, 30])

    def test_sparse_no_static_sequence_uses_actual_sampled_history_length(self):
        s = RTCStrategy(params={
            "sample_range": 3,
            "history_sample_count": 5,
            "future_length": 1,
        })
        ep = _ep(st=0, ed=100, no_static_frames=[0, 10, 20, 30])

        result = s.compute(ep, 20)

        np.testing.assert_array_equal(result["history_indices"], [0, 10])
        assert result["current_index"] == 20
        np.testing.assert_array_equal(result["future_indices"], [30])


# ---------------------------------------------------------------------------
# Post-processing (4n+1 alignment)
# ---------------------------------------------------------------------------


class TestPostProcess:

    def test_4n_plus_1_alignment(self):
        """With frame_align_to=4, total length should be 4k+1."""
        s = FixedWindowStrategy(
            params={"future_length": 6},
            post_process={"frame_align_to": 4},
        )
        result = s.compute(_ep(), 50)
        total = len(result["all_indices"])
        assert (total - 1) % 4 == 0, f"Expected 4k+1, got {total}"

    def test_already_aligned_no_padding(self):
        """If already 4k+1, no padding should be added."""
        # 4 future + 1 current = 5 = 4*1+1
        s = FixedWindowStrategy(
            params={"future_length": 4},
            post_process={"frame_align_to": 4},
        )
        result = s.compute(_ep(), 50)
        assert len(result["all_indices"]) == 5

    def test_alignment_disabled_by_default(self):
        s = FixedWindowStrategy(params={"future_length": 6})
        result = s.compute(_ep(), 50)
        assert len(result["all_indices"]) == 7  # 1 + 6, no padding

    def test_padding_uses_last_frame(self):
        s = FixedWindowStrategy(
            params={"future_length": 2},
            post_process={"frame_align_to": 4},
        )
        result = s.compute(_ep(), 50)
        # Raw: [50, 51, 52] = 3 frames, padded to 5 (4*1+1)
        indices = result["all_indices"].tolist()
        assert len(indices) == 5
        # Padding should repeat the last real frame (52)
        assert indices[3] == 52
        assert indices[4] == 52


# ---------------------------------------------------------------------------
# from_config with full params
# ---------------------------------------------------------------------------


class TestFromConfig:

    def test_fixed_window_from_config(self):
        cfg = {
            "type": "fixed_window",
            "params": {"history_length": 2, "future_length": 8},
            "post_process": {"frame_align_to": 4},
        }
        s = WindowStrategy.from_config(cfg)
        assert isinstance(s, FixedWindowStrategy)
        result = s.compute(_ep(), 50)
        total = len(result["all_indices"])
        assert (total - 1) % 4 == 0

    def test_rtc_from_config(self):
        cfg = {
            "type": "rtc",
            "params": {"sample_range": 10, "history_sample_count": 3, "future_length": 5},
        }
        s = WindowStrategy.from_config(cfg)
        assert isinstance(s, RTCStrategy)
        result = s.compute(_ep(), 50)
        assert len(result["future_indices"]) == 5


# ---------------------------------------------------------------------------
# Margin API tests (left_margin / right_margin / required_margins)
# ---------------------------------------------------------------------------


class TestMarginAPI:
    """Tests for the margin properties used by WindowMarginFilter auto-injection."""

    # ── Base class defaults ────────────────────────────────────────────────

    def test_base_left_margin_default(self):
        """Base WindowStrategy: left_margin defaults to 0."""
        # Use FixedWindowStrategy with no history as a proxy for the base
        s = FixedWindowStrategy()
        assert s.left_margin == 0

    def test_base_right_margin_default(self):
        """Base WindowStrategy: right_margin defaults to action_horizon."""
        s = FixedWindowStrategy(action_horizon=8)
        assert s.right_margin == 8

    # ── FixedWindowStrategy margins ────────────────────────────────────────

    def test_fixed_left_margin(self):
        """left_margin = history_length * history_interval."""
        s = FixedWindowStrategy(params={"history_length": 3, "history_interval": 4})
        assert s.left_margin == 12

    def test_fixed_right_margin_future_dominates(self):
        """right_margin = max(future_length * future_interval, action_horizon)."""
        s = FixedWindowStrategy(
            params={"future_length": 5, "future_interval": 2},
            action_horizon=4,
        )
        assert s.right_margin == max(10, 4)  # future=10 > action_horizon=4

    def test_fixed_right_margin_action_horizon_dominates(self):
        s = FixedWindowStrategy(
            params={"future_length": 2, "future_interval": 1},
            action_horizon=16,
        )
        assert s.right_margin == 16  # action_horizon=16 > future=2

    def test_fixed_no_history_no_future(self):
        """With no history/future params, margins should reflect action_horizon."""
        s = FixedWindowStrategy(action_horizon=10)
        assert s.left_margin == 0
        assert s.right_margin == 10

    # ── ActionChunkStrategy margins ─────────────────────────────────────────

    def test_action_chunk_left_margin(self):
        """left_margin = chunk_size + overlap."""
        s = ActionChunkStrategy(params={"action_chunk_size": 8, "overlap": 3})
        assert s.left_margin == 11

    def test_action_chunk_left_margin_no_overlap(self):
        s = ActionChunkStrategy(params={"action_chunk_size": 10})
        assert s.left_margin == 10

    def test_action_chunk_right_margin(self):
        """right_margin = max(future_length * future_interval, action_horizon)."""
        s = ActionChunkStrategy(
            params={"action_chunk_size": 5, "future_length": 3, "future_interval": 2},
            action_horizon=8,
        )
        assert s.right_margin == max(6, 8)  # action_horizon dominates

    # ── RTCStrategy margins ─────────────────────────────────────────────────

    def test_rtc_left_margin(self):
        """left_margin = sample_range."""
        s = RTCStrategy(params={"sample_range": 15, "history_sample_count": 3})
        assert s.left_margin == 15

    def test_rtc_right_margin(self):
        """right_margin = max(future, action_horizon)."""
        s = RTCStrategy(
            params={"sample_range": 10, "future_length": 4, "future_interval": 2},
            action_horizon=6,
        )
        assert s.right_margin == max(8, 6)  # future=8 dominates

    # ── required_margins accounts for padding policy ─────────────────────────

    def test_required_margins_both_padding_enabled(self):
        """When left_padding and right_padding are both True, both margins are 0."""
        s = FixedWindowStrategy(
            params={"history_length": 3, "future_length": 5},
            action_horizon=10,
            left_padding=True,
            right_padding=True,
        )
        lm, rm = s.required_margins
        assert lm == 0
        assert rm == 0

    def test_required_margins_both_padding_disabled(self):
        """When both padding flags are False, required_margins = (left_margin, right_margin)."""
        s = FixedWindowStrategy(
            params={"history_length": 2, "history_interval": 3, "future_length": 1},
            action_horizon=16,
            left_padding=False,
            right_padding=False,
        )
        lm, rm = s.required_margins
        assert lm == s.left_margin   # 2*3 = 6
        assert rm == s.right_margin  # max(1, 16) = 16

    def test_required_margins_left_padding_only(self):
        """Only left_padding=True: left margin suppressed, right margin preserved."""
        s = FixedWindowStrategy(
            params={"history_length": 4, "future_length": 2},
            action_horizon=8,
            left_padding=True,
            right_padding=False,
        )
        lm, rm = s.required_margins
        assert lm == 0               # left padding enabled -> suppress
        assert rm == s.right_margin  # max(2, 8) = 8

    def test_required_margins_right_padding_only(self):
        """Only right_padding=True: right margin suppressed, left margin preserved."""
        s = FixedWindowStrategy(
            params={"history_length": 3, "history_interval": 2, "future_length": 4},
            action_horizon=2,
            left_padding=False,
            right_padding=True,
        )
        lm, rm = s.required_margins
        assert lm == s.left_margin  # 3*2 = 6
        assert rm == 0              # right padding enabled -> suppress

    def test_required_margins_rtc_no_padding(self):
        """RTCStrategy with no padding: required_margins reflects sample_range."""
        s = RTCStrategy(
            params={"sample_range": 12, "history_sample_count": 3, "future_length": 2},
            action_horizon=5,
            left_padding=False,
            right_padding=False,
        )
        lm, rm = s.required_margins
        assert lm == 12          # sample_range
        assert rm == max(2, 5)   # action_horizon dominates


class TestStrategyFromWindowCfg:
    """The single YAML->strategy assembly shared by dataset and frame_index."""

    def test_event_window_params_reach_strategy(self):
        from x2robot_dataset_v2.strategies.window_strategy import (
            EventWindowStrategy,
            strategy_from_window_cfg,
        )

        s = strategy_from_window_cfg({
            "type": "event_window",
            "params": {
                "min_clip_length": 7,
                "max_clip_length": 33,
                "skip_interval": 3,
            },
        })
        assert isinstance(s, EventWindowStrategy)
        assert s.params["min_clip_length"] == 7
        assert s.params["max_clip_length"] == 33
        assert s.params["skip_interval"] == 3
        assert s.single_anchor is True

    def test_fixed_window_temporal_params_from_window_cfg(self):
        from x2robot_dataset_v2.strategies.window_strategy import (
            FixedWindowStrategy,
            strategy_from_window_cfg,
        )

        s = strategy_from_window_cfg({
            "type": "fixed_window",
            "history_length": 4,
            "history_interval": 2,
            "future_length": 8,
        })
        assert isinstance(s, FixedWindowStrategy)
        assert s.params["history_length"] == 4
        assert s.params["history_interval"] == 2
        assert s.params["future_length"] == 8

    def test_precomputed_window_config_is_reused(self):
        from x2robot_dataset_v2.common.window_config import WindowConfig
        from x2robot_dataset_v2.strategies.window_strategy import (
            strategy_from_window_cfg,
        )

        cfg = {"type": "fixed_window", "history_length": 2, "action_horizon": 16}
        wc = WindowConfig.from_config(cfg)
        s = strategy_from_window_cfg(cfg, window_config=wc)
        # window_config is consumed at construction: action params must come
        # from the precomputed instance.
        assert s.action_horizon == 16
