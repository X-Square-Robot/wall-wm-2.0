"""TaskBalanceStrategy -- per-source task-level sampling count strategies.

Provides a strategy hierarchy for computing per-task absolute sample counts
within a single data source.  Used by ``X2RobotSampler`` during the sampling
pipeline.

Three concrete strategies are provided:

- ``PowerLawBalance``: count_i based on ``n_i^alpha`` reweighting (alpha=0 uniform, alpha=1 natural).
- ``CosineWarmupBalance``: alpha varies per epoch via cosine interpolation.
- ``StaticCountBalance``: fixed per-task sample counts.

When no ``task_balance`` is configured, the default behavior is natural-
proportion sampling (equivalent to ``PowerLawBalance(alpha=1.0)``).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

# Registry for YAML-driven construction
TASK_BALANCE_REGISTRY: Dict[str, type] = {}


def register_task_balance(name: str):
    """Decorator to register a TaskBalanceStrategy subclass under *name*."""
    def decorator(cls):
        TASK_BALANCE_REGISTRY[name] = cls
        return cls
    return decorator


class TaskBalanceStrategy(ABC):
    """Task-level sampling count strategy.

    Given per-task available counts (frames or episodes) and the current epoch,
    returns absolute sample counts for each task.

    Attributes
    ----------
    unit : str
        Granularity of task-balance control. ``"frames"`` (default) means the
        strategy's counts are applied to frame counts; ``"episodes"``
        means the sampler should select whole episodes per task instead;
        ``"events"`` means the sampler selects whole event sub-episodes and
        emits one anchor index per selected event (requires event-sliced
        data, e.g. the ``event_clip`` filter).
        The sampler reads this via ``getattr(strategy, 'unit', 'frames')``.
    """

    unit: str = "frames"

    @abstractmethod
    def compute_counts(
        self,
        task_available_counts: Dict[str, int],
        epoch: int = 0,
        *,
        task_episode_counts: Optional[Dict[str, int]] = None,
        **_: Any,
    ) -> Dict[str, int]:
        """Return per-task absolute sample counts.

        Parameters
        ----------
        task_available_counts:
            ``{task_name: num_available}`` -- the number of available
            frames/episodes per task within the data source (granularity
            matches ``self.unit``).
        epoch:
            Current training epoch (used by epoch-dependent strategies).
        task_episode_counts:
            Optional ``{task_name: num_episodes}`` supplied by the sampler
            regardless of ``self.unit``. Strategies that need cross-granularity
            info (e.g. average episode length) consume it; others ignore.
        **_:
            Reserved for future sampler-supplied metadata; ignore if unused.

        Returns
        -------
        Dict[str, int]
            ``{task_name: count}`` -- how many to sample from each task.
        """
        ...

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @staticmethod
    def from_config(cfg: Dict[str, Any]) -> TaskBalanceStrategy:
        """Construct a strategy from a YAML config dict.

        Expected format::

            task_balance:
              type: power_law
              params:
                alpha: 0.3
              unit: episodes  # optional, default "frames"

        or::

            task_balance:
              type: cosine_warmup
              params:
                tau_start: 1.0
                tau_end: 5.0
                warmup_epochs: 10

        or::

            task_balance:
              type: static_count
              params:
                counts_per_task:
                  pick_up_cup: 323
                  pour_water: 200

        Parameters
        ----------
        cfg : dict
            Config dict with keys ``type``, ``params`` (optional), and
            ``unit`` (optional, ``"frames"``, ``"episodes"`` or ``"events"``).
        """
        strategy_type = cfg.get("type", "power_law")
        if strategy_type not in TASK_BALANCE_REGISTRY:
            raise ValueError(
                f"Unknown task_balance type: {strategy_type!r}. "
                f"Available: {list(TASK_BALANCE_REGISTRY.keys())}"
            )
        cls = TASK_BALANCE_REGISTRY[strategy_type]
        params = cfg.get("params", {})
        strategy = cls(**params)

        # Apply unit override if specified in config
        unit = cfg.get("unit", "frames")
        if unit not in ("frames", "episodes", "events"):
            raise ValueError(
                f"task_balance unit must be 'frames', 'episodes' or 'events', "
                f"got {unit!r}"
            )
        strategy.unit = unit

        return strategy


@register_task_balance("power_law")
class PowerLawBalance(TaskBalanceStrategy):
    r"""Power-law reweighting: ``count_i \propto n_i^\alpha``.

    - ``alpha = 0``: uniform across tasks (ignore available counts).
    - ``alpha = 1``: natural proportion (proportional to available counts).
    - ``0 < alpha < 1``: up-weight rare tasks, down-weight frequent ones.

    Parameters
    ----------
    alpha:
        Power-law exponent.  Default 0.3 (moderate up-weighting of rare tasks).
    counts_per_task:
        Optional external count basis (task -> count), e.g. the ``tasks:``
        block merged from ``sources_include`` files (v1's weighted-sampling
        counts).  It shapes ONLY the relative weights ``w_i^alpha``; unlisted
        tasks fall back to their index-derived availability.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        counts_per_task: Optional[Dict[str, int]] = None,
    ) -> None:
        self.alpha = alpha
        self.counts_per_task: Optional[Dict[str, int]] = (
            dict(counts_per_task) if counts_per_task else None
        )

    def compute_counts(
        self,
        task_available_counts: Dict[str, int],
        epoch: int = 0,
        **_: Any,
    ) -> Dict[str, int]:
        return _power_law_counts(
            task_available_counts,
            self.alpha,
            weight_basis=self.counts_per_task,
        )

    def __repr__(self) -> str:
        return (
            f"PowerLawBalance(alpha={self.alpha}, "
            f"external_counts={bool(self.counts_per_task)})"
        )


@register_task_balance("cosine_warmup")
class CosineWarmupBalance(TaskBalanceStrategy):
    r"""Cosine-warmup balance: ``\alpha`` varies per epoch.

    The temperature ``\tau`` is interpolated from ``tau_start`` to ``tau_end``
    using a cosine schedule over ``warmup_epochs``.  The effective power-law
    exponent is ``\alpha = 1 / \tau``.

    - ``tau = 1``: ``alpha = 1`` (natural proportion).
    - ``tau -> inf``: ``alpha -> 0`` (uniform).
    - Typical: ``tau_start=1.0, tau_end=5.0`` -- starts natural, warms up
      toward more uniform sampling.

    Parameters
    ----------
    tau_start:
        Initial temperature.  Default 1.0.
    tau_end:
        Final temperature.  Default 5.0.
    warmup_epochs:
        Number of epochs for the cosine schedule.  Default 10.
    """

    def __init__(
        self,
        tau_start: float = 1.0,
        tau_end: float = 5.0,
        warmup_epochs: int = 10,
    ) -> None:
        if warmup_epochs < 1:
            raise ValueError(f"warmup_epochs must be >= 1, got {warmup_epochs}")
        self.tau_start = tau_start
        self.tau_end = tau_end
        self.warmup_epochs = warmup_epochs

    def _compute_alpha(self, epoch: int) -> float:
        """Compute the effective alpha for the given epoch."""
        progress = min(epoch / self.warmup_epochs, 1.0)
        tau = (
            self.tau_start
            + (self.tau_end - self.tau_start)
            * (1 - math.cos(math.pi * progress))
            / 2
        )
        return 1.0 / tau

    def compute_counts(
        self,
        task_available_counts: Dict[str, int],
        epoch: int = 0,
        **_: Any,
    ) -> Dict[str, int]:
        alpha = self._compute_alpha(epoch)
        return _power_law_counts(task_available_counts, alpha)

    def __repr__(self) -> str:
        return (
            f"CosineWarmupBalance(tau_start={self.tau_start}, "
            f"tau_end={self.tau_end}, warmup_epochs={self.warmup_epochs})"
        )


@register_task_balance("static_count")
class StaticCountBalance(TaskBalanceStrategy):
    """Fixed per-task sample counts.

    Directly specifies how many samples each task should contribute,
    clamped to the available count for each task.

    Tasks not listed in ``counts_per_task`` but present in ``task_available_counts``
    will receive count 0 (excluded from sampling).

    Parameters
    ----------
    counts_per_task:
        ``{task_name: count}`` -- desired number of samples per task.
    """

    def __init__(self, counts_per_task: Dict[str, int]) -> None:
        if not counts_per_task:
            raise ValueError("counts_per_task must be a non-empty dict")
        self.counts_per_task = dict(counts_per_task)

    def compute_counts(
        self,
        task_available_counts: Dict[str, int],
        epoch: int = 0,
        **_: Any,
    ) -> Dict[str, int]:
        result: Dict[str, int] = {}
        for task, available in task_available_counts.items():
            specified = self.counts_per_task.get(task, 0)
            # Keep the requested target visible to sampler diagnostics. The
            # sampler caps frame-level targets at available frames.
            result[task] = specified
        return result

    def __repr__(self) -> str:
        return f"StaticCountBalance(counts_per_task={self.counts_per_task})"


@register_task_balance("episode_scaled")
class EpisodeScaledBalance(TaskBalanceStrategy):
    """Episode-count input, frame-level sampling.

    User specifies a target **episode** count per task. The strategy converts
    it to a frame-level target via the task's **average episode length**:

    ``count_frames_i = round(target_episodes_i * mean_frames_per_episode_i)``

    Sampling is then performed at frame granularity (``unit == "frames"``),
    so the resulting frames may come from any subset of that task's episodes
    -- unlike ``static_count`` with ``unit: episodes``, which forces whole
    episodes and inherits their frame distribution.

    Tasks not listed in ``counts_per_task`` receive count 0.

    Parameters
    ----------
    counts_per_task:
        ``{task_name: target_episode_count}``. Non-empty.
    """

    def __init__(self, counts_per_task: Dict[str, int]) -> None:
        if not counts_per_task:
            raise ValueError("counts_per_task must be a non-empty dict")
        self.counts_per_task = dict(counts_per_task)

    @property
    def unit(self) -> str:
        return "frames"

    @unit.setter
    def unit(self, value: str) -> None:
        # Guard against YAML ``unit: episodes`` overriding via from_config --
        # this strategy is defined by frame-level sampling of an
        # episode-derived budget; mixing paths would break the arithmetic.
        if value != "frames":
            raise ValueError(
                f"EpisodeScaledBalance only supports unit='frames', got {value!r}"
            )

    def compute_counts(
        self,
        task_available_counts: Dict[str, int],
        epoch: int = 0,
        *,
        task_episode_counts: Optional[Dict[str, int]] = None,
        **_: Any,
    ) -> Dict[str, int]:
        if task_episode_counts is None:
            raise ValueError(
                "EpisodeScaledBalance requires task_episode_counts from the sampler"
            )
        result: Dict[str, int] = {}
        for task, n_frames in task_available_counts.items():
            n_eps = task_episode_counts.get(task, 0)
            target_eps = self.counts_per_task.get(task, 0)
            if n_eps <= 0 or target_eps <= 0:
                result[task] = 0
                continue
            avg_len = n_frames / n_eps
            result[task] = int(round(target_eps * avg_len))
        return result

    def __repr__(self) -> str:
        return f"EpisodeScaledBalance(counts_per_task={self.counts_per_task})"


# ======================================================================
# Internal helpers
# ======================================================================


def _power_law_counts(
    task_available_counts: Dict[str, int],
    alpha: float,
    weight_basis: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Compute power-law sample counts: ``count_i ~ w_i^alpha / sum(w_j^alpha) * total_budget``.

    ``weight_basis`` only shapes the *relative* weights (``w_i``); it defaults
    to the availability counts.  The epoch budget and the per-task ceiling are
    always anchored to ``task_available_counts`` -- the data that actually
    exists.
    """
    if not task_available_counts:
        return {}

    basis = weight_basis or task_available_counts

    weights: Dict[str, float] = {}
    for task, available in task_available_counts.items():
        if available <= 0:
            continue  # nothing to draw from, regardless of its weight
        w = basis.get(task, available)
        if w > 0:
            weights[task] = w ** alpha

    total_weight = sum(weights.values())
    if total_weight <= 0:
        return {t: 0 for t in task_available_counts}

    total_budget = sum(task_available_counts.values())
    result: Dict[str, int] = {}
    for task, w in weights.items():
        target = max(1, round(total_budget * w / total_weight))
        result[task] = min(target, task_available_counts[task])

    # Tasks with 0 available
    for task in task_available_counts:
        if task not in result:
            result[task] = 0

    return result
