"""LIBERO eval-config params.

Imported by the shared config schema on every host, including ones without
LIBERO installed, so this module must stay dependency-free (stdlib only).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class LiberoEnvParams:
    """LIBERO-specific env settings used when ``env.type == "libero"``."""

    task_suite_name: str = "libero_spatial"
    initial_states_path: str = "DEFAULT"
    num_trials_per_task: int = 50
    task_indices: Optional[list] = None
    # Per-episode simulator-step budget. None means the protocol's per-suite
    # value (steps.py: 220-520 depending on suite). Set it only to run shorter
    # on purpose; doing so warns, because the number stops being comparable
    # with a published LIBERO score.
    max_steps: "int | None" = None
    # Safety net on chunk count only -- the step budget above is what normally
    # ends an episode. Sized so it cannot bind first: the longest protocol
    # budget is 520 steps and a short action horizon walks few steps per chunk.
    # The old default of 22 WAS the terminator, which made episode length
    # max_infer_times x action_horizon.
    max_infer_times: int = 1000
    # Render-skip is enabled by default. Listed task ids always render every
    # simulator step for contact-sensitive tasks.
    skip_intermediate_render: bool = True
    force_render_task_indices: Optional[list] = None
    # Rebuild the simulator for every episode instead of only on task changes.
    # This is mainly a debugging option because it changes the simulator RNG path.
    rebuild_env_per_episode: bool = False
    rollout_dir: Optional[str] = None
    rollout_fps: int = 30
