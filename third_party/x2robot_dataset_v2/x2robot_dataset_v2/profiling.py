"""Non-invasive pipeline profiler for X2RobotDataset.

Usage::

    dataset, sampler = X2RobotDataset.from_config("data.yml")
    dataset.enable_profiling(n_batches=3)

    loader = DataLoader(dataset, collate_fn=dataset.collate_fn, ...)
    for batch in loader:
        ...  # profile reports are printed automatically

    dataset.disable_profiling()

The profiler injects a lightweight ``_profile`` dict into each sample's
data dict during ``__getitem__``.  This dict flows through the pipeline
alongside the data, is collected and aggregated in ``collate_fn``, then
removed before the batch is returned.  When profiling is disabled, the
overhead is a single ``getattr`` check per sample -- effectively zero.
"""

from __future__ import annotations

from typing import Dict, List, Optional

# ──────────────────────────────────────────────────────────────────────
# Report formatting
# ──────────────────────────────────────────────────────────────────────

_BAR_WIDTH = 20


def _bar(fraction: float) -> str:
    filled = int(round(fraction * _BAR_WIDTH))
    return "\u2588" * filled + "\u2591" * (_BAR_WIDTH - filled)


def format_profile_report(
    sample_profiles: List[Dict[str, float]],
    batch_profile: Dict[str, float],
    epilogue_profile: Optional[Dict[str, float]] = None,
    batch_idx: int = 0,
) -> str:
    """Format a human-readable profile report for one batch.

    Parameters
    ----------
    sample_profiles:
        Per-sample ``{stage_name: seconds}`` dicts collected from
        ``__getitem__``.
    batch_profile:
        ``{stage_name: seconds}`` for batch-level stages (collation,
        epilogue_total, generators).
    epilogue_profile:
        Optional ``{step_name: seconds}`` for epilogue internal steps.
    batch_idx:
        Which batch this report is for (display only).
    """
    bs = len(sample_profiles)
    lines: List[str] = []
    sep = "\u2550" * 55
    lines.append(f"{sep}")
    lines.append(f"  Pipeline Profile (batch #{batch_idx}, bs={bs})")
    lines.append(f"{sep}")

    # ── Sample-level ──────────────────────────────────────────────
    if sample_profiles and any(sample_profiles):
        lines.append(f"Sample-level (avg over {bs} samples):")

        # Aggregate: mean duration per stage, preserve insertion order
        all_stages: Dict[str, List[float]] = {}
        for sp in sample_profiles:
            for name, dur in sp.items():
                all_stages.setdefault(name, []).append(dur)

        stage_avgs = {
            name: sum(durs) / len(durs) for name, durs in all_stages.items()
        }
        total_sample = sum(stage_avgs.values())

        for name, avg in stage_avgs.items():
            frac = avg / total_sample if total_sample > 0 else 0
            lines.append(
                f"  {name:<30s} {avg:.4f}s  {_bar(frac)}  {frac:5.1%}"
            )

        lines.append(f"  {'':─<30s}─────────────────────────────────")
        lines.append(f"  {'total per sample':<30s} {total_sample:.4f}s")
    else:
        lines.append("Sample-level: (no data)")

    lines.append("")

    # ── Batch-level ───────────────────────────────────────────────
    lines.append("Batch-level:")
    batch_total = 0.0
    for name, dur in batch_profile.items():
        if name == "epilogue_total" and epilogue_profile:
            lines.append(f"  {name:<30s} {dur:.4f}s")
            ep_items = list(epilogue_profile.items())
            max_dur = max(epilogue_profile.values()) if epilogue_profile else 0
            for i, (step, sdur) in enumerate(ep_items):
                prefix = "\u2514\u2500" if i == len(ep_items) - 1 else "\u251c\u2500"
                marker = "  \u25c4 bottleneck" if sdur == max_dur and sdur > 0 else ""
                lines.append(f"    {prefix} {step:<26s} {sdur:.4f}s{marker}")
        else:
            lines.append(f"  {name:<30s} {dur:.4f}s")
        batch_total += dur

    lines.append(f"  {'':─<30s}─────────────────────────────────")
    lines.append(f"  {'total batch-level':<30s} {batch_total:.4f}s")
    lines.append(sep)
    return "\n".join(lines)
