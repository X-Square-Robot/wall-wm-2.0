"""Turn streaming-scheduler /health snapshots into the ``stream/*`` panel.

Two questions this answers, neither of which the loss curve can:

* **balance** — is what we actually trained on shaped like the target mix?
  The scheduler's ``delivered`` is issue-time accounting (expired leases and
  dropped packs count toward it), so conformance is measured on ``consumed``.
  Shares are windowed by differencing consecutive polls: cumulative shares
  would be meaningless under ``cosine_warmup``, whose target itself anneals
  with ``epoch_float``.
* **freshness** — is the buffer turning over, or are we re-sampling the same
  residents?  ``fresh_ratio`` (first generation vs repeats) and ``coverage``
  (how much of the corpus has been touched at all) are the real signals; age
  and usage percentiles are supporting detail.  Oversampled tasks legitimately
  repeat, so read the ratio as a trend, not a pass/fail.

Kept free of heavy imports so it is unit-testable on its own (the trainer is
only a thin caller).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Scalars copied straight out of the snapshot (no window needed).
_FRESHNESS_LEVELS = (
    "coverage",
    "resident_usage_p90",
    "exhausted_resident_frac",
    "resident_age_s_p50",
    "resident_age_s_p90",
)
_BUFFER_LEVELS = ("buffer_fill", "evict_rate_eps_s", "active_leases")
_INGEST_LEVELS = ("probe_ms_avg", "oversized_skipped")
_BALANCE_LEVELS = ("tasks_never_delivered", "tasks_with_delivery")


class StreamMetricsPoller:
    """Stateful differ: feed it /health snapshots, get wandb-ready scalars.

    The first call only seeds the baseline (levels are still emitted); every
    later call adds the windowed metrics.
    """

    def __init__(self) -> None:
        self._prev: Optional[Dict[str, Any]] = None

    def update(
        self,
        health: Dict[str, Any],
        *,
        target_ratios: Optional[Sequence[float]] = None,
        task_names: Optional[Sequence[str]] = None,
        task_types: Optional[Sequence[str]] = None,
    ) -> Tuple[Dict[str, float], Optional[str]]:
        """Return ``(wandb scalars, worst-deviating task description)``."""
        delivered = np.asarray(
            health.get("delivered_anchors_by_task") or [], dtype=np.float64
        )
        consumed = np.asarray(
            health.get("consumed_anchors_by_task") or [], dtype=np.float64
        )
        fresh_block = health.get("freshness") or {}
        prev, self._prev = self._prev, {
            "delivered": delivered,
            "consumed": consumed,
            "fresh": float(fresh_block.get("delivered_fresh_anchors", 0.0)),
            "repeat": float(fresh_block.get("delivered_repeat_anchors", 0.0)),
        }

        out: Dict[str, float] = {}
        _copy(out, fresh_block, _FRESHNESS_LEVELS, "stream/freshness/")
        _copy(out, health, _BUFFER_LEVELS, "stream/buffer/")
        _copy(out, health.get("ingest") or {}, _INGEST_LEVELS, "stream/buffer/")
        _copy(out, health.get("balance") or {}, _BALANCE_LEVELS, "stream/balance/")
        _copy(
            out,
            health.get("progress") or {},
            ("epoch_float", "delivered_total"),
            "stream/progress/",
        )

        if (
            prev is None
            or delivered.size == 0
            or delivered.size != prev["delivered"].size
            or consumed.size != prev["consumed"].size
        ):
            return out, None  # first poll, or the task table changed

        # Counters are cumulative and reset on a scheduler restart -> clamp,
        # so a restart shows an idle window instead of negative shares.
        d_consumed = np.maximum(consumed - prev["consumed"], 0.0)
        d_delivered = np.maximum(delivered - prev["delivered"], 0.0)
        worst = None

        if d_delivered.sum() > 0:
            # < 1 means anchors were issued but never trained on (expired
            # leases, dropped packs): the direct read-out of delivery loss
            out["stream/balance/consumed_over_issued"] = float(
                d_consumed.sum() / d_delivered.sum()
            )

        window = d_consumed.sum()
        target = np.asarray(target_ratios or [], dtype=np.float64)
        if window > 0 and target.size == d_consumed.size and target.sum() > 0:
            actual = d_consumed / window
            target = target / target.sum()
            deviation = np.abs(actual - target)
            out["stream/balance/l1"] = float(deviation.sum())  # 0 ideal, 2 worst
            out["stream/balance/max_dev"] = float(deviation.max())
            names: List[str] = list(task_names or [])
            i = int(np.argmax(deviation))
            if i < len(names):
                worst = f"{names[i]}(a={actual[i]:.4f},t={target[i]:.4f})"
            out.update(_by_type(actual, target, task_types))

        d_fresh = max(self._prev["fresh"] - prev["fresh"], 0.0)
        d_repeat = max(self._prev["repeat"] - prev["repeat"], 0.0)
        if d_fresh + d_repeat > 0:
            out["stream/freshness/fresh_ratio"] = d_fresh / (d_fresh + d_repeat)
        return out, worst


def _by_type(
    actual: np.ndarray,
    target: np.ndarray,
    task_types: Optional[Sequence[str]],
) -> Dict[str, float]:
    """Per-task shares aggregated by episode_type.

    At production scale the per-task L1 is unreadable: ~8k tasks whose target
    shares span five orders of magnitude means most of them have not yet earned
    their first anchor, so L1 sits near its ceiling for a very long time purely
    as a budget artifact. Summing the same shares per source type collapses that
    long tail and makes the real skew visible -- "x2 is over-fed while robomind
    is at zero" -- which is the question the panel exists to answer.
    """
    types = list(task_types or [])
    if len(types) != actual.size:
        return {}
    out: Dict[str, float] = {}
    order = sorted(set(types))
    index = {t: i for i, t in enumerate(order)}
    a_agg = np.zeros(len(order), dtype=np.float64)
    t_agg = np.zeros(len(order), dtype=np.float64)
    for i, t in enumerate(types):
        a_agg[index[t]] += actual[i]
        t_agg[index[t]] += target[i]
    # signed so one line per type reads both directions (> 0 is over-fed)
    for t, a_i, t_i in zip(order, a_agg, t_agg):
        out[f"stream/balance/by_type/{t}/dev"] = float(a_i - t_i)
    # the readable headline: same metric as l1 but free of the long tail
    out["stream/balance/l1_by_type"] = float(np.abs(a_agg - t_agg).sum())
    # a whole source type the target wants but the window never trained on
    out["stream/balance/types_starved"] = float(int(((t_agg > 0) & (a_agg <= 0)).sum()))
    return out


def _copy(out, src, keys, prefix) -> None:
    for key in keys:
        value = src.get(key)
        if value is not None:
            out[f"{prefix}{key}"] = float(value)
