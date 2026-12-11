"""Tests for TaskBalanceStrategy hierarchy."""

from __future__ import annotations

import math

import pytest

from x2robot_dataset_v2.samplers.task_balance import (
    TASK_BALANCE_REGISTRY,
    CosineWarmupBalance,
    EpisodeScaledBalance,
    PowerLawBalance,
    StaticCountBalance,
    TaskBalanceStrategy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TASK_COUNTS = {"pick": 1000, "place": 100, "pour": 10}


# ---------------------------------------------------------------------------
# PowerLawBalance
# ---------------------------------------------------------------------------


class TestPowerLawBalance:

    def test_alpha_zero_uniform(self):
        """alpha=0 -> all tasks get equal (roughly uniform) counts."""
        s = PowerLawBalance(alpha=0.0)
        total_budget = sum(TASK_COUNTS.values())
        counts = s.compute_counts(TASK_COUNTS)
        assert set(counts.keys()) == set(TASK_COUNTS.keys())
        # All values should be integers
        for task, cnt in counts.items():
            assert isinstance(cnt, int), f"{task}: expected int, got {type(cnt)}"
        # Total may be less than budget when small tasks are capped at available
        assert sum(counts.values()) <= total_budget
        # With alpha=0 (uniform), each task target is total/n but capped at available
        target_per_task = total_budget // len(TASK_COUNTS)
        for task, cnt in counts.items():
            expected = min(target_per_task, TASK_COUNTS[task])
            assert abs(cnt - expected) <= 1, f"{task}: {cnt} not close to {expected}"

    def test_alpha_one_natural_proportion(self):
        """alpha=1 -> counts proportional to frame counts (natural proportion)."""
        s = PowerLawBalance(alpha=1.0)
        total_budget = sum(TASK_COUNTS.values())
        counts = s.compute_counts(TASK_COUNTS)
        assert set(counts.keys()) == set(TASK_COUNTS.keys())
        # Total must equal budget
        assert sum(counts.values()) == total_budget
        # Each task count should be proportional to its available frames
        for task, avail in TASK_COUNTS.items():
            expected = avail  # alpha=1 means count == available
            # Allow small rounding difference
            assert abs(counts[task] - expected) <= 1, (
                f"{task}: {counts[task]} not close to {expected}"
            )

    def test_intermediate_alpha_upweights_rare(self):
        """0 < alpha < 1 -> rare tasks get more than their natural share."""
        s = PowerLawBalance(alpha=0.3)
        total_budget = sum(TASK_COUNTS.values())
        counts = s.compute_counts(TASK_COUNTS)
        # "pour" is rarest: its count fraction should be higher than natural proportion
        natural_pour_fraction = TASK_COUNTS["pour"] / sum(TASK_COUNTS.values())
        rebalanced_pour_fraction = counts["pour"] / sum(counts.values())
        assert rebalanced_pour_fraction > natural_pour_fraction

    def test_single_task(self):
        """Single task -> count equals the available count."""
        s = PowerLawBalance(alpha=0.5)
        counts = s.compute_counts({"only_task": 500})
        assert counts["only_task"] == 500

    def test_empty_counts(self):
        s = PowerLawBalance(alpha=0.5)
        counts = s.compute_counts({})
        assert counts == {}

    def test_epoch_is_ignored(self):
        """PowerLawBalance is epoch-independent."""
        s = PowerLawBalance(alpha=0.3)
        c0 = s.compute_counts(TASK_COUNTS, epoch=0)
        c10 = s.compute_counts(TASK_COUNTS, epoch=10)
        for task in TASK_COUNTS:
            assert c0[task] == c10[task]


# ---------------------------------------------------------------------------
# CosineWarmupBalance
# ---------------------------------------------------------------------------


class TestCosineWarmupBalance:

    def test_epoch_zero_is_natural(self):
        """At epoch=0 with tau_start=1 -> alpha=1 -> natural proportion."""
        s = CosineWarmupBalance(tau_start=1.0, tau_end=5.0, warmup_epochs=10)
        total_budget = sum(TASK_COUNTS.values())
        counts = s.compute_counts(TASK_COUNTS, epoch=0)
        assert set(counts.keys()) == set(TASK_COUNTS.keys())
        assert sum(counts.values()) == total_budget
        # alpha=1/1=1 -> natural proportion (count ~ available)
        for task, avail in TASK_COUNTS.items():
            assert abs(counts[task] - avail) <= 1

    def test_warmup_end_more_uniform(self):
        """At epoch=warmup_epochs with tau_end=5 -> alpha=0.2 -> more uniform."""
        s = CosineWarmupBalance(tau_start=1.0, tau_end=5.0, warmup_epochs=10)
        counts_start = s.compute_counts(TASK_COUNTS, epoch=0)
        counts_end = s.compute_counts(TASK_COUNTS, epoch=10)
        total = sum(TASK_COUNTS.values())
        # Total may be less than budget when small tasks are capped
        assert sum(counts_end.values()) <= total

        # Rare task ("pour") should have higher fraction at warmup end
        frac_pour_start = counts_start["pour"] / sum(counts_start.values())
        frac_pour_end = counts_end["pour"] / sum(counts_end.values())
        assert frac_pour_end > frac_pour_start
        # Frequent task ("pick") should have lower fraction at warmup end
        frac_pick_start = counts_start["pick"] / sum(counts_start.values())
        frac_pick_end = counts_end["pick"] / sum(counts_end.values())
        assert frac_pick_end < frac_pick_start

    def test_beyond_warmup_clamped(self):
        """Epochs beyond warmup_epochs should use tau_end."""
        s = CosineWarmupBalance(tau_start=1.0, tau_end=5.0, warmup_epochs=10)
        c10 = s.compute_counts(TASK_COUNTS, epoch=10)
        c100 = s.compute_counts(TASK_COUNTS, epoch=100)
        for task in TASK_COUNTS:
            assert c10[task] == c100[task]

    def test_alpha_computation(self):
        """Verify _compute_alpha at key points."""
        s = CosineWarmupBalance(tau_start=1.0, tau_end=5.0, warmup_epochs=10)
        # epoch=0 -> progress=0 -> tau=1.0 -> alpha=1.0
        assert abs(s._compute_alpha(0) - 1.0) < 1e-6
        # epoch=10 -> progress=1 -> tau=5.0 -> alpha=0.2
        assert abs(s._compute_alpha(10) - 0.2) < 1e-6
        # epoch=5 -> progress=0.5 -> cosine midpoint
        alpha_mid = s._compute_alpha(5)
        assert 0.2 < alpha_mid < 1.0

    def test_invalid_warmup_epochs(self):
        with pytest.raises(ValueError, match="warmup_epochs must be >= 1"):
            CosineWarmupBalance(warmup_epochs=0)


# ---------------------------------------------------------------------------
# StaticCountBalance
# ---------------------------------------------------------------------------


class TestStaticCountBalance:

    def test_fixed_counts_respected(self):
        """Specified counts are returned as-is for sampler diagnostics."""
        s = StaticCountBalance(counts_per_task={"pick": 100, "place": 100})
        counts = s.compute_counts({"pick": 1000, "place": 50})
        assert isinstance(counts["pick"], int)
        assert isinstance(counts["place"], int)
        # Both get the specified count, even if place only has 50 available
        # The sampler caps targets above available frames.
        assert counts["pick"] == 100
        assert counts["place"] == 100

    def test_unspecified_task_gets_zero(self):
        """Tasks in data but not in counts_per_task get count 0."""
        s = StaticCountBalance(counts_per_task={"pick": 100})
        counts = s.compute_counts({"pick": 1000, "place": 50, "pour": 10})
        assert counts["pick"] == 100
        assert counts["place"] == 0
        assert counts["pour"] == 0

    def test_specified_task_not_in_data(self):
        """Tasks in counts_per_task but not in data are ignored.
        Tasks in data get their specified target count."""
        s = StaticCountBalance(counts_per_task={"pick": 100, "nonexistent": 200})
        counts = s.compute_counts({"pick": 50})
        assert counts["pick"] == 100  # specified count, not capped
        assert "nonexistent" not in counts

    def test_empty_counts_raises(self):
        with pytest.raises(ValueError, match="non-empty dict"):
            StaticCountBalance(counts_per_task={})

    def test_epoch_independent(self):
        s = StaticCountBalance(counts_per_task={"pick": 100, "place": 200})
        c0 = s.compute_counts({"pick": 500, "place": 300}, epoch=0)
        c5 = s.compute_counts({"pick": 500, "place": 300}, epoch=5)
        for task in ("pick", "place"):
            assert c0[task] == c5[task]


# ---------------------------------------------------------------------------
# EpisodeScaledBalance
# ---------------------------------------------------------------------------


class TestEpisodeScaledBalance:

    def test_scales_by_average_episode_length(self):
        """target_frames = target_eps * (total_frames / num_episodes)."""
        s = EpisodeScaledBalance(counts_per_task={"pick": 5, "place": 2})
        # pick: 1000 frames / 10 eps = avg 100 -> 5 * 100 = 500
        # place: 300 frames / 6 eps  = avg 50  -> 2 * 50  = 100
        counts = s.compute_counts(
            {"pick": 1000, "place": 300},
            task_episode_counts={"pick": 10, "place": 6},
        )
        assert counts["pick"] == 500
        assert counts["place"] == 100

    def test_unspecified_task_gets_zero(self):
        s = EpisodeScaledBalance(counts_per_task={"pick": 3})
        counts = s.compute_counts(
            {"pick": 900, "place": 500},
            task_episode_counts={"pick": 9, "place": 5},
        )
        assert counts["pick"] == 300
        assert counts["place"] == 0

    def test_zero_episodes_gives_zero(self):
        s = EpisodeScaledBalance(counts_per_task={"pick": 5})
        counts = s.compute_counts(
            {"pick": 0}, task_episode_counts={"pick": 0}
        )
        assert counts["pick"] == 0

    def test_rounding(self):
        """avg length non-integer -> round(target_eps * avg)."""
        s = EpisodeScaledBalance(counts_per_task={"pick": 3})
        # 250 / 7 = 35.714..., 3 * 35.714 = 107.14 -> rounds to 107
        counts = s.compute_counts(
            {"pick": 250}, task_episode_counts={"pick": 7}
        )
        assert counts["pick"] == 107

    def test_missing_episode_counts_raises(self):
        s = EpisodeScaledBalance(counts_per_task={"pick": 1})
        with pytest.raises(ValueError, match="task_episode_counts"):
            s.compute_counts({"pick": 100})

    def test_unit_is_frames(self):
        s = EpisodeScaledBalance(counts_per_task={"pick": 1})
        assert s.unit == "frames"

    def test_unit_override_rejected(self):
        s = EpisodeScaledBalance(counts_per_task={"pick": 1})
        with pytest.raises(ValueError, match="only supports unit='frames'"):
            s.unit = "episodes"

    def test_from_config_rejects_episodes_unit(self):
        cfg = {
            "type": "episode_scaled",
            "params": {"counts_per_task": {"pick": 5}},
            "unit": "episodes",
        }
        with pytest.raises(ValueError, match="only supports unit='frames'"):
            TaskBalanceStrategy.from_config(cfg)

    def test_empty_counts_raises(self):
        with pytest.raises(ValueError, match="non-empty dict"):
            EpisodeScaledBalance(counts_per_task={})

    def test_from_config(self):
        cfg = {
            "type": "episode_scaled",
            "params": {"counts_per_task": {"pick": 10, "place": 20}},
        }
        s = TaskBalanceStrategy.from_config(cfg)
        assert isinstance(s, EpisodeScaledBalance)
        assert s.counts_per_task == {"pick": 10, "place": 20}
        assert s.unit == "frames"


# ---------------------------------------------------------------------------
# Base-class kwarg compatibility (sampler passes task_episode_counts always)
# ---------------------------------------------------------------------------


class TestKwargCompat:
    """Existing strategies must accept (and ignore) task_episode_counts."""

    def test_power_law_ignores_episode_counts(self):
        s = PowerLawBalance(alpha=0.5)
        c1 = s.compute_counts(TASK_COUNTS)
        c2 = s.compute_counts(TASK_COUNTS, task_episode_counts={"pick": 1})
        assert c1 == c2

    def test_cosine_warmup_ignores_episode_counts(self):
        s = CosineWarmupBalance(warmup_epochs=5)
        c1 = s.compute_counts(TASK_COUNTS, epoch=2)
        c2 = s.compute_counts(TASK_COUNTS, epoch=2, task_episode_counts={"pick": 1})
        assert c1 == c2

    def test_static_count_ignores_episode_counts(self):
        s = StaticCountBalance(counts_per_task={"pick": 42})
        c1 = s.compute_counts({"pick": 100, "place": 50})
        c2 = s.compute_counts(
            {"pick": 100, "place": 50},
            task_episode_counts={"pick": 5, "place": 3},
        )
        assert c1 == c2


# ---------------------------------------------------------------------------
# unit attribute
# ---------------------------------------------------------------------------


class TestUnitAttribute:

    def test_default_unit_is_frames(self):
        strategy = PowerLawBalance(alpha=0.3)
        assert strategy.unit == "frames"

    def test_unit_from_config(self):
        cfg = {"type": "power_law", "params": {"alpha": 0.5}, "unit": "episodes"}
        s = TaskBalanceStrategy.from_config(cfg)
        assert s.unit == "episodes"

    def test_unit_default_from_config(self):
        cfg = {"type": "power_law", "params": {"alpha": 0.5}}
        s = TaskBalanceStrategy.from_config(cfg)
        assert s.unit == "frames"

    def test_unit_events_from_config(self):
        cfg = {
            "type": "cosine_warmup",
            "params": {"tau_start": 1.0, "tau_end": 5.0, "warmup_epochs": 10},
            "unit": "events",
        }
        s = TaskBalanceStrategy.from_config(cfg)
        assert s.unit == "events"

    def test_episode_scaled_rejects_events_unit(self):
        cfg = {
            "type": "episode_scaled",
            "params": {"counts_per_task": {"pick": 5}},
            "unit": "events",
        }
        with pytest.raises(ValueError, match="only supports unit='frames'"):
            TaskBalanceStrategy.from_config(cfg)

    def test_invalid_unit_rejected(self):
        cfg = {"type": "power_law", "params": {"alpha": 0.5}, "unit": "clips"}
        with pytest.raises(ValueError, match="frames.*episodes.*events"):
            TaskBalanceStrategy.from_config(cfg)


# ---------------------------------------------------------------------------
# from_config factory
# ---------------------------------------------------------------------------


class TestFromConfig:

    def test_registry_contains_all(self):
        assert "power_law" in TASK_BALANCE_REGISTRY
        assert "cosine_warmup" in TASK_BALANCE_REGISTRY
        assert "static_count" in TASK_BALANCE_REGISTRY
        assert "episode_scaled" in TASK_BALANCE_REGISTRY

    def test_power_law_from_config(self):
        cfg = {"type": "power_law", "params": {"alpha": 0.5}}
        s = TaskBalanceStrategy.from_config(cfg)
        assert isinstance(s, PowerLawBalance)
        assert s.alpha == 0.5

    def test_cosine_warmup_from_config(self):
        cfg = {
            "type": "cosine_warmup",
            "params": {"tau_start": 2.0, "tau_end": 10.0, "warmup_epochs": 20},
        }
        s = TaskBalanceStrategy.from_config(cfg)
        assert isinstance(s, CosineWarmupBalance)
        assert s.tau_start == 2.0
        assert s.warmup_epochs == 20

    def test_static_count_from_config(self):
        cfg = {
            "type": "static_count",
            "params": {"counts_per_task": {"pick": 100, "place": 50}},
        }
        s = TaskBalanceStrategy.from_config(cfg)
        assert isinstance(s, StaticCountBalance)
        assert s.counts_per_task == {"pick": 100, "place": 50}

    def test_default_type_is_power_law(self):
        cfg = {"params": {"alpha": 0.7}}
        s = TaskBalanceStrategy.from_config(cfg)
        assert isinstance(s, PowerLawBalance)

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown task_balance type"):
            TaskBalanceStrategy.from_config({"type": "nonexistent"})


class TestPowerLawExternalCounts:
    """power_law with counts_per_task (merged from sources_include tasks)."""

    def test_from_config_accepts_counts_per_task(self):
        # Regression: sources_include merges tasks into
        # task_balance.params.counts_per_task; this used to TypeError.
        s = TaskBalanceStrategy.from_config(
            {"type": "power_law",
             "params": {"alpha": 0.3, "counts_per_task": {"a": 100}}}
        )
        assert s.counts_per_task == {"a": 100}

    def test_external_counts_weight_basis(self):
        s = PowerLawBalance(alpha=1.0, counts_per_task={"a": 90, "b": 10})
        counts = s.compute_counts({"a": 50, "b": 50, "c": 100})
        # alpha=1: proportional to basis; c (unlisted) keeps index-derived 100.
        assert counts["a"] > counts["b"]
        assert counts["c"] == 100

    def test_without_external_counts_behavior_unchanged(self):
        base = PowerLawBalance(alpha=0.3)
        ext = PowerLawBalance(alpha=0.3, counts_per_task=None)
        avail = {"a": 10, "b": 1000}
        assert base.compute_counts(avail) == ext.compute_counts(avail)
