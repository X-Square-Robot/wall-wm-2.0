"""RoboTwin eval-config params.

Imported by the shared config schema on every host, including ones without
RoboTwin installed, so this module must stay dependency-free (stdlib only).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class RobotwinEnvParams:
    """RoboTwin-specific env settings used when ``env.type == "robotwin"``.

    ``task_name``/``task_config`` are required; the empty-string defaults are
    placeholders validated when the env is built (like ``LiberoEnvParams``).
    """

    # One task, or several to sweep in a single process. A list amortizes the
    # model load (~200s) across tasks instead of paying it per task; episodes
    # stay grouped by task so a switch costs one scene rebuild, not one per
    # episode.
    task_name: "str | list[str]" = ""
    task_config: str = ""
    robotwin_path: Optional[str] = None
    # Action space: "ee" (end-effector) or "joint".
    control_mode: str = "ee"
    # ---- episode selection ----
    num_episodes: int = 1
    start_episode: int = 0
    seed_base: Optional[int] = None
    # If False, replay the expert planner per seed and only accept seeds whose
    # expert demo succeeds; if True, use the first seed as-is (no expert filter).
    skip_expert_seed_filter: bool = True
    # Seed-retry budget when searching for a stable episode setup.
    max_seed_tries: int = 20
    instruction_type: str = "unseen"
    # ---- rollout limits (these interact) ----
    # Chunk cap (max model inferences); effective rounds are also bounded by
    # Safety net on chunk count only; the per-episode step budget is what
    # normally ends an episode. Sized so it cannot bind first: the longest
    # official budget is 1700 steps, and a short action horizon walks few steps
    # per chunk (1700 steps at horizon 4 needs 425 chunks). A cap of 50 silently
    # truncated exactly the long-horizon tasks the step budget was fixed for.
    max_infer_times: int = 2000
    # Hard cap on simulator steps per episode.
    # Per-episode simulator-step budget. None means RoboTwin's own per-task
    # limit (task_config/_eval_step_limit.yml, 51 tasks, 300-1700), which is the
    # official yardstick: a global default silently gave long-horizon tasks a
    # shorter deadline than the benchmark allows and made results incomparable.
    # Set it only to run shorter on purpose; doing so warns.
    max_steps: "int | None" = None
    # Upper bound on sim steps taken from one predicted chunk before
    # re-planning. A model whose action horizon is shorter walks fewer:
    # this truncates, it does not pad.
    replan_steps: int = 10
    planner_yml_dir: Optional[str] = None
    # Episode replay MP4s, same field names as the other simulators. RoboTwin's
    # own eval_video hook is not used: it writes into an ffmpeg process the
    # caller must build and own, from the same head_camera frames available here.
    # Refuse to run when the per-episode instruction cannot be generated. The
    # policy is conditioned on that text; falling back to the task name gives
    # every episode the same string and evaluates a different specification than
    # training used. Set False to accept the degraded prompt knowingly.
    require_episode_instructions: bool = True
    rollout_dir: Optional[str] = None
    rollout_fps: int = 25
    # ---- debug logging toggles (forwarded to RoboTwin via os.environ) ----
    disable_topp: bool = False
    log_ee_plan: bool = False
    log_ee_plan_fail_detail: bool = False
    log_action_debug: bool = False
    log_action_debug_steps: int = 5  # only meaningful when log_action_debug

    def __post_init__(self):
        if self.control_mode not in ("ee", "joint"):
            raise ValueError(
                f"robotwin.control_mode must be 'ee' or 'joint', got {self.control_mode!r}"
            )
