"""LIBERO's per-suite episode step budget.

RoboTwin ships its budget with the simulator (``task_config/_eval_step_limit.yml``)
so harrix reads it from the install. LIBERO does not: the benchmark package
carries only robosuite's global ``horizon=1000``, and the per-suite limits are a
property of the *evaluation protocol* rather than of the simulator. They are the
standard LIBERO / OpenVLA ``run_libero_eval`` values, and this repo has to carry
its own copy to score comparably.

The comments are the protocol's own justification: each budget clears the
longest demonstration in that suite's training set with room to spare.

Dependency-free by design -- ``params.py``'s rule applies here too, so a host
without LIBERO can still reason about the budget.
"""

from __future__ import annotations

# suite -> simulator steps per episode, excluding the warmup steps that settle
# the scene before the policy is asked for anything.
_OFFICIAL_STEP_LIMITS = {
    "libero_spatial": 220,  # longest training demo: 193 steps
    "libero_object": 280,  # longest training demo: 254 steps
    "libero_goal": 300,  # longest training demo: 270 steps
    "libero_10": 520,  # longest training demo: 505 steps
    "libero_90": 400,  # longest training demo: 373 steps
}

# Used when a suite is not in the table. Deliberately the largest official
# budget rather than a round number: a suite we do not recognise must not be
# scored on a *shorter* deadline than any suite we do, because that failure
# looks like a weak policy rather than a missing table entry.
_UNLISTED_SUITE_FALLBACK = max(_OFFICIAL_STEP_LIMITS.values())


def official_step_limit(task_suite_name: str) -> int:
    """Return the protocol's step budget for one episode of ``task_suite_name``."""

    return _OFFICIAL_STEP_LIMITS.get(task_suite_name, _UNLISTED_SUITE_FALLBACK)


def known_suites() -> list[str]:
    return sorted(_OFFICIAL_STEP_LIMITS)


__all__ = ["known_suites", "official_step_limit"]
