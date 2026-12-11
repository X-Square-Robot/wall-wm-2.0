"""Evaluation driver entry point.

Entrypoint: ``python -m harrix.e2e_infer.drivers --config <yaml>``
(or ``python -m harrix.e2e_infer``, which is the documented spelling).

One driver: the model lives in this process and drives every env through the
chunk-level primitives, so the episode loop exists exactly once. Sharding
across GPUs or pods is the launcher's job, not a driver mode.

Task selection is a flag rather than a YAML edit: a run names its tasks
directly, and the full suite is ``--all-tasks``. Config paths are resolved
against the harrix checkout rather than against the config's own directory.
"""

from __future__ import annotations

import dataclasses
import sys

import tyro

from harrix.e2e_infer.config import (
    autofill_from_checkpoint,
    load_eval_config,
)


@dataclasses.dataclass
class Args:
    """Command line for one evaluation run."""

    config: str
    """Path to the evaluation YAML."""

    tasks: str | None = None
    """Comma-separated task names, overriding the config's task_name."""

    all_tasks: bool = False
    """Run every task in the env's suite. Mutually exclusive with --tasks."""

    log_dir: str | None = None
    """Where reports and logs go, overriding the config."""

    num_episodes: int | None = None
    """Episodes per task, overriding the config. For short runs."""


def _selected_tasks(args: Args) -> list[str] | None:
    """The task list this invocation asks for, or None to leave the config be."""

    if args.all_tasks and args.tasks:
        raise SystemExit(
            "--all-tasks and --tasks both select tasks; pass one or the other"
        )
    if args.tasks:
        names = [name.strip() for name in args.tasks.split(",") if name.strip()]
        if not names:
            raise SystemExit("--tasks was given but names no task")
        return names
    if args.all_tasks:
        from harrix.e2e_infer.envs.robotwin.tasks import AGILEX_SUITE

        return list(AGILEX_SUITE)
    return None


def apply_overrides(cfg, args: Args):
    """Fold the command-line selections into the loaded config.

    Overriding the loaded object rather than rewriting the YAML is the point:
    a sed'd copy in /tmp loses the config's own directory, which is what made
    relative paths inside it resolve against the wrong root.
    """

    env_params = getattr(cfg.env, cfg.env.type, None)

    tasks = _selected_tasks(args)
    if tasks is not None:
        if env_params is None or not hasattr(env_params, "task_name"):
            raise SystemExit(
                f"env.type={cfg.env.type!r} has no task_name to override; "
                "--tasks and --all-tasks only apply to task-based simulators"
            )
        env_params.task_name = tasks

    if args.num_episodes is not None:
        if env_params is None or not hasattr(env_params, "num_episodes"):
            raise SystemExit(
                f"env.type={cfg.env.type!r} has no num_episodes to override"
            )
        env_params.num_episodes = args.num_episodes

    if args.log_dir is not None:
        cfg.runtime.log_dir = args.log_dir
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(Args, args=argv)
    cfg = load_eval_config(args.config)
    cfg = autofill_from_checkpoint(cfg)
    cfg = apply_overrides(cfg, args)

    from harrix.e2e_infer.drivers.inproc import run

    return run(cfg)


if __name__ == "__main__":
    # Propagate the shard result: a run whose episodes crashed must not
    # look successful to whatever scheduled it.
    sys.exit(main())
