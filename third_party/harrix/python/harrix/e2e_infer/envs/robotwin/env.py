from __future__ import annotations

import importlib
import logging
import os
import random
from typing import Any

import numpy as np
import yaml

from harrix.e2e_infer.envs.base import BaseEnv
from harrix.e2e_infer.envs.registry import register_env
from harrix.e2e_infer.envs.robotwin.planner_config import resolve_planner_yml_dir
from harrix.e2e_infer.envs.rollout import EpisodeRecorder, resolve_rollout_dir
from harrix.e2e_infer.config import EvalConfig
from harrix.utils.robotwin_paths import prepare_robotwin_import_context
from harrix.common.robot_state_action import RobotStateActionData
from harrix.e2e_infer.envs.robotwin.utils import (
    _euler_xyz_to_quat_wxyz,
    _quat_wxyz_to_euler_xyz,
    _quat_wxyz_to_rot6d,
    _rot6d_to_quat_wxyz,
    encode_robotwin_obs,
)
from x2robot_utils.geometry import compose_state_and_delta_to_abs_6d

logger = logging.getLogger(__name__)

# How many instruction candidates to generate per episode before drawing one.
#
# This was num_episodes, which is not a property of the episode at all: the
# generator's truncation is not a prefix (the pool for 3 differs from the first
# three of the pool for 50), so a short run and a full run of the same seeds
# were conditioned on different language.
#
# The upper bound is not usable as a default: RoboTwin's own 1_000_000 expands
# the placeholder combinations into a million-entry list and takes ~47s, per
# episode. 100 costs a few milliseconds and is ample to draw from.
_INSTRUCTION_POOL_SIZE = 100


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def _abs_if_relative(base_dir: str, path: str | None) -> str | None:
    if not path or os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))


def _patch_transforms3d_numpy2() -> None:
    """Make transforms3d 0.4.x work under NumPy 2.0.

    Its conversion funcs do ``np.array(x, dtype=float64, copy=False)``, which NumPy
    2.0 turns into a hard error whenever a copy is needed -- e.g. a float32 SAPIEN
    ``pose.q``. RoboTwin task ``check_success`` (e.g. move_can_pot's
    ``t3d.euler.quat2euler(self.can.get_pose().q)``) then raises ``ValueError:
    Unable to avoid copy``, which the expert-seed filter catches and treats as
    "unsolvable" -> all seeds rejected -> the task silently scores 0. Wrap the
    public conversion funcs so ndarray args are coerced to contiguous float64 first
    (then the inner ``copy=False`` never needs to copy). Idempotent.
    """
    import functools

    try:
        import transforms3d
    except ImportError:
        return

    for modname in ("euler", "quaternions", "axangles", "affines", "_gohlketransforms"):
        mod = getattr(transforms3d, modname, None)
        if mod is None:
            continue
        for fname in list(vars(mod)):
            fn = vars(mod)[fname]
            if (
                not callable(fn)
                or fname.startswith("_")
                or getattr(fn, "_np2patched", False)
                or getattr(fn, "__module__", "") != mod.__name__
            ):
                continue

            def _make(orig):
                @functools.wraps(orig)
                def wrapper(*args, **kwargs):
                    args = tuple(
                        np.ascontiguousarray(a, dtype=np.float64)
                        if isinstance(a, np.ndarray)
                        else a
                        for a in args
                    )
                    return orig(*args, **kwargs)

                wrapper._np2patched = True
                return wrapper

            setattr(mod, fname, _make(fn))


def _task_names(task_name) -> list[str]:
    """Accept one task or several; a YAML string and a YAML list both work."""
    if isinstance(task_name, str):
        return [task_name] if task_name else []
    return [str(name) for name in (task_name or [])]


def _head_camera_frame(raw_obs):
    """The one thing a shared recorder cannot know: where this sim keeps pixels."""
    try:
        return raw_obs["observation"]["head_camera"]["rgb"]
    except (KeyError, TypeError):
        return None


@register_env("robotwin")
class RobotwinEnv(BaseEnv):
    """RoboTwin (SAPIEN) eval env bound to one ``(task_name, task_config)``.

    Implements the chunk-level ``BaseEnv`` contract for the in-process driver:
    ``reset_episode`` opens a fresh SAPIEN scene (searching seeds for a stable,
    optionally expert-verified setup), and ``execute_chunk`` rolls out one
    predicted action chunk. Observation packing happens eagerly inside those two
    methods (``_encode_model_obs``), so the ``encode_observation`` classmethod
    hook is intentionally a no-op identity.
    """

    def __init__(self, cfg: EvalConfig, worker_id: int) -> None:
        self._cfg = cfg
        self._robotwin_cfg = cfg.env.robotwin
        self._worker_id = worker_id
        self._task_names = _task_names(self._robotwin_cfg.task_name)
        self._task_name = self._task_names[0] if self._task_names else ""
        self._task_config = self._robotwin_cfg.task_config
        self._control_mode = self._robotwin_cfg.control_mode
        self._robotwin_path = (
            self._robotwin_cfg.robotwin_path
            or os.environ.get("ROBOTWIN_PATH", "")
        )
        if not self._robotwin_path:
            raise ValueError("robotwin.robotwin_path or ROBOTWIN_PATH is required")
        if not self._task_name or not self._task_config:
            raise ValueError("robotwin.task_name and robotwin.task_config are required")

        self._set_env_flags()
        prepare_robotwin_import_context(self._robotwin_path)
        # Fix transforms3d-vs-NumPy2 so RoboTwin check_success (e.g. move_can_pot)
        # doesn't crash on float32 quaternions and get silently scored 0.
        _patch_transforms3d_numpy2()

        from envs import CONFIGS_PATH
        from envs.utils.create_actor import UnStableError

        try:
            from generate_episode_instructions import generate_episode_descriptions
        except ImportError as error:
            # This module lives in RoboTwin's description/utils, which is not on
            # sys.path by default. Losing it silently swaps the per-episode
            # natural-language instruction the policy was trained on for the bare
            # task name, so the run measures a different conditioning than
            # training used. Record why; _resolve_instruction decides whether
            # that is fatal.
            generate_episode_descriptions = None
            self._instruction_import_error = f"{type(error).__name__}: {error}"
        else:
            self._instruction_import_error = None

        self._configs_path = CONFIGS_PATH
        self._unstable_error = UnStableError
        self._generate_episode_descriptions = generate_episode_descriptions
        self._task_args = self._load_task_args()
        self._env_args = self._build_env_args()
        self._task_env = self._build_task_env()
        self._episode_open = False
        self._instruction_degraded_logged = False
        self._recorder = EpisodeRecorder(
            resolve_rollout_dir(
                self._robotwin_cfg.rollout_dir, log_dir=cfg.runtime.log_dir
            ),
            fps=self._robotwin_cfg.rollout_fps,
        )
        self._seed_cursor = None

        from harrix.model_executors.vga.engines.native.engine import VGAInferConfig

        self._infer_config = VGAInferConfig(
            checkpoint_path=cfg.model.checkpoint_path,
            train_config_path=cfg.model.train_config_path,
            norm_key=cfg.model.norm_key,
            device="cuda",
            model_device="cuda",
        )
        self._infer_config.control_mode = self._control_mode
        self._infer_config.replan_steps = self._robotwin_cfg.replan_steps
        # Chunk length for the env-side dof_mask. Explicit eval config wins,
        # else the typed task contract (the value the model actually emits).
        _ah = cfg.model.action_horizon
        if _ah is None:
            _ah = self._infer_config.cfg.task.action_horizon
        self._action_horizon = int(_ah)

        # Typed task contract is the single source (loader guarantees both
        # fields are present).
        task = self._infer_config.cfg.task
        self._dof_config = dict(task.dof_config)
        self._agent_pos_config = dict(task.agent_pos_config)
        self._predict_action_keys = list(self._dof_config.keys())
        self._state_data: RobotStateActionData | None = None
        self._last_obs: dict | None = None
        self._instruction = self._task_name.replace("_", " ")
        self._task_desc = self._instruction

    @classmethod
    def enumerate_episodes(cls, cfg: EvalConfig) -> list[tuple]:
        r_cfg = cfg.env.robotwin
        names = _task_names(r_cfg.task_name)
        if not names or not r_cfg.task_config:
            raise ValueError("robotwin.task_name and robotwin.task_config are required")
        start = int(r_cfg.start_episode)
        # Grouped by task: a switch rebuilds the scene, so keep each task's
        # episodes contiguous rather than interleaving them.
        return [
            (name, r_cfg.task_config, start + i)
            for name in names
            for i in range(int(r_cfg.num_episodes))
        ]

    @classmethod
    def encode_observation(cls, raw_obs: dict) -> dict:
        # Identity: RobotwinEnv packs the adapter bundle eagerly in
        # _encode_model_obs during reset/execute, so the obs handed back from
        # there is already model-ready and needs no further encoding here.
        return raw_obs

    @classmethod
    def max_infer_rounds(cls, cfg: EvalConfig) -> int:
        """Chunk-count safety net only; the step budget terminates the episode.

        This used to convert a step budget into chunks by dividing by
        replan_steps, but replan_steps only truncates a chunk -- a model whose
        action horizon is shorter walks fewer steps per round, so episodes were
        cut to (action_horizon / replan_steps) of the intended budget with no
        error and a plausible-looking report. reset_episode now publishes the
        real per-episode step budget and the driver meters steps directly.
        """

        return max(1, int(cfg.env.robotwin.max_infer_times))

    def reset_episode(self, ep_id: tuple) -> dict:
        """Open a fresh episode for ``ep_id = (task_name, task_config, ep_idx)``.

        Searches seeds from ``seed_base() + ep_idx`` for a stable setup (and, when
        expert filtering is on, an expert-solvable one), sets the instruction, and
        returns ``{"obs": bundle, "instruction": str, "task_desc": str}``.
        """
        task_name, task_config, ep_idx = ep_id
        if task_config != self._task_config:
            raise ValueError(
                f"env bound to task_config={self._task_config!r}, got {task_config!r}; "
                "task_config selects the embodiment and cannot change mid-run"
            )
        if task_name != self._task_name:
            self._switch_task(task_name)

        if self._episode_open:
            self._close_task_env()

        env_args = {k: v for k, v in self._env_args.items() if k != "seed"}
        max_tries = max(1, int(self._robotwin_cfg.max_seed_tries))
        # First episode of the task (cursor None, ep_idx 0) starts at the seed base;
        # every later episode continues from the carried-forward cursor so the seed
        # stream is contiguous and never revisits a rejected/used scene.
        if self._seed_cursor is not None:
            base_seed = self._seed_cursor
        else:
            base_seed = self._seed_base() + int(ep_idx)
        seed_cursor = base_seed
        last_error = None
        episode_info = None
        while seed_cursor < base_seed + max_tries:
            tries_left = base_seed + max_tries - seed_cursor
            try:
                seed, episode_info = self._resolve_seed_and_episode_info(
                    int(ep_idx), first_seed=seed_cursor, max_tries=tries_left
                )
            except Exception as e:
                raise RuntimeError(
                    f"Could not resolve a stable Robotwin episode for ep={ep_idx} "
                    f"from seed={seed_cursor} within {tries_left} seed tries"
                ) from e
            try:
                self._task_env.setup_demo(
                    now_ep_num=int(ep_idx), seed=seed, is_test=True, **env_args
                )
                break
            except Exception as e:
                last_error = e
                self._close_task_env()
                seed_cursor = seed + 1
        else:
            raise RuntimeError(
                f"Could not set up stable Robotwin eval episode for ep={ep_idx} "
                f"in {max_tries} seed tries"
            ) from last_error

        # carry forward: next episode continues from the seed after this success
        self._seed_cursor = seed + 1
        self._episode_open = True
        self._instruction = self._resolve_instruction(episode_info, seed)
        self._task_env.set_instruction(instruction=self._instruction)

        raw_obs = self._task_env.get_obs()
        self._recorder.begin(f"{self._task_name}_ep{int(ep_idx)}")
        self._recorder.add(_head_camera_frame(raw_obs))
        encoded_obs = self._encode_model_obs(raw_obs)
        return {
            "obs": encoded_obs,
            "instruction": self._instruction,
            "task_desc": self._task_name.replace("_", " "),
            "max_steps": self._episode_step_budget(self._task_name),
        }

    def execute_chunk(self, actions: np.ndarray) -> dict:
        """Roll out one predicted action chunk (up to ``replan_steps`` sim steps).

        Returns ``{"obs": bundle, "done": bool, "steps": int}``; ``done`` means
        the task succeeded during this chunk.
        """
        if self._state_data is None:
            raise RuntimeError("execute_chunk called before reset_episode")

        actions = np.asarray(actions, dtype=np.float32)
        while actions.ndim > 2 and actions.shape[0] == 1:
            actions = actions.squeeze(0)
        self._state_data.save_action_data(
            actions, predict_action_keys=self._predict_action_keys
        )

        env_action_type = "qpos" if self._control_mode == "joint" else "ee"
        env_traj = actions
        if env_action_type == "ee":
            env_traj = self._serialize_ee_actions(self._state_data)

        replan_steps = max(1, int(self._robotwin_cfg.replan_steps))
        env_traj = env_traj[:replan_steps]

        steps = 0
        last_obs = None
        done = False
        for action in env_traj:
            self._task_env.take_action(
                np.asarray(action, dtype=np.float32),
                action_type=env_action_type,
            )
            steps += 1
            last_obs = self._task_env.get_obs()
            self._recorder.add(_head_camera_frame(last_obs))
            if getattr(self._task_env, "eval_success", False):
                done = True
                break
            # Sim step budget exhausted: stop stepping but do NOT set done -- done
            # signals success to the driver, and a step-limit hit is a failure.
            # The driver's per-episode step budget (published by reset_episode)
            # stops re-scheduling this worker, so the episode ends as not-success.
            if self._task_env.take_action_cnt >= getattr(self._task_env, "step_lim", 99999):
                break

        if last_obs is None:
            last_obs = self._task_env.get_obs()
        encoded_obs = self._encode_model_obs(last_obs)
        return {"obs": encoded_obs, "done": done, "steps": steps}

    def finalize_episode(self, success: bool) -> None:
        self._recorder.end(success=success)

    def shutdown(self) -> None:
        self._close_task_env(clear_cache=False)

    def _set_env_flags(self) -> None:
        if self._robotwin_cfg.disable_topp:
            os.environ["ROBOTWIN_DISABLE_TOPP"] = "1"
        else:
            os.environ.pop("ROBOTWIN_DISABLE_TOPP", None)
        if self._robotwin_cfg.log_ee_plan:
            os.environ["ROBOTWIN_LOG_EE_PLAN"] = "1"
        if self._robotwin_cfg.log_ee_plan_fail_detail:
            os.environ["ROBOTWIN_LOG_EE_PLAN_FAIL_DETAIL"] = "1"
        if self._robotwin_cfg.log_action_debug:
            os.environ["ROBOTWIN_LOG_ACTION_DEBUG"] = "1"
            os.environ["ROBOTWIN_LOG_ACTION_DEBUG_STEPS"] = str(
                self._robotwin_cfg.log_action_debug_steps
            )

    def _official_step_limit(self, task_name: str) -> int:
        """RoboTwin's own per-task budget, the benchmark's yardstick.

        Mirrors _base_task.py: read task_config/_eval_step_limit.yml and fall
        back to 1000 for a task the file does not list.
        """

        path = os.path.join(self._configs_path, "_eval_step_limit.yml")
        # A task the table does not list is ordinary -- RoboTwin's own fallback
        # covers it. A table that cannot be read is not: it hands every task the
        # 1000-step fallback, which truncates the 300-1700 range this method
        # exists to honour, so it must not be reported as "not listed".
        try:
            limits = _load_yaml(path) or {}
        except Exception as error:
            logger.error(
                "cannot read the RoboTwin step-limit table %s (%r); EVERY task "
                "now gets the 1000-step fallback instead of its official budget, "
                "so long-horizon tasks will be cut short",
                path,
                error,
            )
            return 1000
        if task_name not in limits:
            logger.warning(
                "%s not listed in %s; using RoboTwin's 1000-step fallback",
                task_name,
                path,
            )
            return 1000
        try:
            return int(limits[task_name])
        except (TypeError, ValueError) as error:
            logger.error(
                "%s has a non-integer step limit %r in %s (%r); using RoboTwin's "
                "1000-step fallback",
                task_name,
                limits[task_name],
                path,
                error,
            )
            return 1000

    def _episode_step_budget(self, task_name: str) -> int:
        official = self._official_step_limit(task_name)
        override = self._robotwin_cfg.max_steps
        if override is None:
            return official
        if int(override) < official:
            logger.warning(
                "robotwin.max_steps=%s is below task %r's official limit %s; "
                "results are not comparable with the RoboTwin benchmark",
                override,
                task_name,
                official,
            )
        return int(override)

    def _switch_task(self, task_name: str) -> None:
        """Rebind this env to another task without reloading the model.

        Four things are task-scoped: the task class, the task name inside
        env_args, the seed cursor -- which must restart, or the new task would
        continue the previous task's seed stream and stop being reproducible on
        its own -- and whether a degraded instruction has been reported.
        """

        if task_name not in self._task_names:
            raise ValueError(
                f"task {task_name!r} is not in robotwin.task_name={self._task_names}"
            )
        if self._episode_open:
            self._close_task_env()
        self._task_name = task_name
        self._env_args["task_name"] = task_name
        self._task_env = self._build_task_env()
        self._seed_cursor = None
        self._instruction = task_name.replace("_", " ")
        self._task_desc = self._instruction
        # Each task degrades for its own reason, so the once-per-run warning is
        # really once per task: leaving the flag set would report the first
        # degraded task and hide the other 49, which is the silent degradation
        # this reporting exists to remove.
        self._instruction_degraded_logged = False
        logger.info("switched RoboTwin task to %s (model kept loaded)", task_name)

    def _build_task_env(self):
        envs_module = importlib.import_module(f"envs.{self._task_name}")
        env_class = getattr(envs_module, self._task_name)
        return env_class()

    def _load_task_args(self) -> dict:
        path = os.path.join(
            self._robotwin_path, "task_config", f"{self._task_config}.yml"
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Robotwin task config not found: {path}")
        return _load_yaml(path)

    def _build_env_args(self) -> dict:
        embodiment_type = self._task_args.get("embodiment")
        embodiment_config_path = os.path.join(
            self._configs_path, "_embodiment_config.yml"
        )
        embodiment_types = _load_yaml(embodiment_config_path)

        def get_embodiment_file(et):
            robot_file = embodiment_types[et]["file_path"]
            if robot_file is None:
                raise ValueError(f"No embodiment file for {et}")
            return robot_file

        if len(embodiment_type) == 1:
            left_file = right_file = get_embodiment_file(embodiment_type[0])
            dual_arm_embodied = True
        elif len(embodiment_type) == 3:
            left_file = get_embodiment_file(embodiment_type[0])
            right_file = get_embodiment_file(embodiment_type[1])
            dual_arm_embodied = False
        else:
            raise ValueError("embodiment items should be 1 or 3")

        left_embodiment = self._load_embodiment_config(left_file)
        right_embodiment = self._load_embodiment_config(right_file)
        left_base = os.path.normpath(os.path.join(self._robotwin_path, left_file))
        right_base = os.path.normpath(os.path.join(self._robotwin_path, right_file))
        for cfg, base in (
            (left_embodiment, left_base),
            (right_embodiment, right_base),
        ):
            cfg["urdf_path"] = _abs_if_relative(base, cfg.get("urdf_path"))
            cfg["srdf_path"] = _abs_if_relative(base, cfg.get("srdf_path"))

        # "auto" renders the bundled templates against this deployment's
        # RoboTwin path; doing it here rather than in the bash wrapper keeps
        # the documented driver entry point working.
        planner_dir = resolve_planner_yml_dir(
            self._robotwin_cfg.planner_yml_dir,
            robotwin_path=self._robotwin_path,
            embodiment=embodiment_type[0],
            output_root=self._cfg.runtime.log_dir,
        )
        env_args = {
            "task_name": self._task_name,
            "task_config": self._task_config,
            "checkpoint_path": self._cfg.model.checkpoint_path,
            "control_mode": self._control_mode,
            "left_robot_file": os.path.abspath(planner_dir) if planner_dir else left_file,
            "right_robot_file": os.path.abspath(planner_dir) if planner_dir else right_file,
            "left_embodiment_config": left_embodiment,
            "right_embodiment_config": right_embodiment,
            "left_arm_dim": len(left_embodiment["arm_joints_name"][0]),
            "right_arm_dim": len(right_embodiment["arm_joints_name"][1]),
            "eval_mode": True,
            **self._task_args,
            "dual_arm_embodied": dual_arm_embodied,
        }
        if len(embodiment_type) == 3:
            env_args["embodiment_dis"] = embodiment_type[2]
        return env_args

    def _load_embodiment_config(self, robot_file: str) -> dict:
        path = os.path.join(self._robotwin_path, robot_file, "config.yml")
        return _load_yaml(path)

    def _seed_base(self) -> int:
        if self._robotwin_cfg.seed_base is not None:
            return int(self._robotwin_cfg.seed_base)
        # Give each env.seed a disjoint 100k-wide block (offset by 1 so seed=0
        # starts at 100000), matching RoboTwin's eval seed convention.
        return 100000 * (1 + int(self._cfg.env.seed))

    def _resolve_seed_and_episode_info(
        self,
        ep_idx: int,
        first_seed: int | None = None,
        max_tries: int | None = None,
    ) -> tuple[int, dict | None]:
        if first_seed is None:
            first_seed = self._seed_base() + ep_idx
        if max_tries is None:
            max_tries = max(1, int(self._robotwin_cfg.max_seed_tries))

        if self._robotwin_cfg.skip_expert_seed_filter:
            return int(first_seed), None

        env_args = {k: v for k, v in self._env_args.items() if k != "seed"}
        last_error = None
        last_plan_success = None
        last_check_success = None
        for offset in range(max_tries):
            seed = first_seed + offset
            try:
                self._task_env.setup_demo(
                    now_ep_num=ep_idx, seed=seed, is_test=True, **env_args
                )
                episode_info = self._task_env.play_once()
                last_plan_success = bool(self._task_env.plan_success)
                last_check_success = bool(self._task_env.check_success())
                if last_plan_success and last_check_success:
                    return seed, episode_info
                logger.debug(
                    "ep=%s seed=%s rejected by expert filter "
                    "(plan_success=%s check_success=%s)",
                    ep_idx,
                    seed,
                    last_plan_success,
                    last_check_success,
                )
            except Exception as e:
                # Don't let a raising setup/play/check (e.g. a library version
                # bug) be silently treated as "seed unsolvable"; keep retrying
                # but log it, and chain the last one into the final RuntimeError.
                last_error = e
                logger.debug(
                    "ep=%s seed=%s raised during expert filter: %r", ep_idx, seed, e
                )
            finally:
                try:
                    self._task_env.close_env()
                except Exception as close_err:
                    logger.debug(
                        "ep=%s seed=%s close_env failed: %r", ep_idx, seed, close_err
                    )
        raise RuntimeError(
            "Could not find a stable Robotwin episode for "
            f"ep={ep_idx} in {max_tries} seed tries "
            f"(last_plan_success={last_plan_success}, "
            f"last_check_success={last_check_success}, "
            f"disable_topp={self._robotwin_cfg.disable_topp})"
        ) from last_error

    def _resolve_instruction(self, episode_info: dict | None, seed: int) -> str:
        """Return this episode's instruction, or fail loudly rather than degrade.

        Every fallback here replaces varied natural language with one fixed
        string for the whole run. The policy is conditioned on that text, so a
        silent fallback does not lower the score a little -- it evaluates a
        different task specification than the one trained for.
        """

        if self._generate_episode_descriptions is None:
            return self._degraded_instruction(
                "RoboTwin's generate_episode_instructions could not be imported "
                f"({self._instruction_import_error}); it lives in "
                "description/utils, which must be on sys.path"
            )
        # play_once returns the task's self.info; _base_task always seeds
        # info["info"] = {} and 50 of the 51 tasks overwrite it with the scene's
        # placeholder bindings ({"{A}": "001_bottle/base0", "{a}": "left"}).
        # Those keys are what the instruction templates are filled from.
        episode_info_list = [episode_info.get("info") or {}] if episode_info else [{}]
        results = self._generate_candidate_instructions(episode_info_list, seed)
        if results:
            if self._robotwin_cfg.instruction_type in results[0]:
                # The candidate pool is now a pure function of the episode, so
                # keying the draw on the scene seed makes the instruction one too.
                rng = np.random.default_rng(int(seed))
                return str(rng.choice(results[0][self._robotwin_cfg.instruction_type]))
            # Don't silently feed the policy a degraded prompt: a missing
            # instruction_type biases the reported success rate, so make it loud.
            return self._degraded_instruction(
                f"instruction_type={self._robotwin_cfg.instruction_type!r} is "
                f"missing from the generated keys {sorted(results[0])} for task "
                f"{self._task_name!r}"
            )
        # An empty result means the templates could not be filled. Name the
        # actual reason rather than guessing: with the expert filter off there
        # are no placeholder bindings at all, which empties 50 of the 51 tasks.
        if self._robotwin_cfg.skip_expert_seed_filter:
            reason = (
                "skip_expert_seed_filter=True, so play_once never ran and there "
                "are no scene placeholder bindings to fill the templates from; "
                "set robotwin.skip_expert_seed_filter=false (as the shipped "
                "eval configs do) to get per-episode instructions"
            )
        else:
            reason = (
                f"the expert filter supplied bindings {sorted(episode_info_list[0])} "
                "but none of the templates matched -- RoboTwin's task_instruction "
                f"JSON for this task expects a different placeholder set"
            )
        return self._degraded_instruction(
            f"RoboTwin generated no instructions for task {self._task_name!r}: "
            f"{reason}"
        )

    def _generate_candidate_instructions(
        self, episode_info_list: list[dict], seed: int
    ) -> list[dict]:
        """Build this episode's candidate pool as a function of the episode alone.

        RoboTwin's generator draws from the process-global ``random`` module --
        ``random.shuffle`` in ``filter_instructions`` and three ``random.choice``
        calls over the object descriptions -- and ``_base_task`` leaves its own
        ``random.seed`` commented out, so that stream is seeded once per process
        and then advanced by every call. Left alone the pool therefore depends on
        how much ran before it: the same scene at the same seed yields a
        different instruction when another task preceded it in the same process,
        which is precisely the comparison a multi-task sweep makes.

        Seeding from the scene seed removes that dependency; restoring the prior
        state afterwards keeps instruction generation from perturbing the stream
        RoboTwin uses for scene construction, so this changes what the policy is
        told and nothing else.
        """

        state = random.getstate()
        random.seed(int(seed))
        try:
            return self._generate_episode_descriptions(
                self._task_name, episode_info_list, _INSTRUCTION_POOL_SIZE
            )
        finally:
            random.setstate(state)

    def _degraded_instruction(self, reason: str) -> str:
        """Fall back to the task name, loudly -- or refuse to, if configured."""

        if self._robotwin_cfg.require_episode_instructions:
            raise RuntimeError(
                f"{reason}. Every episode would be conditioned on the bare task "
                "name instead of the natural language used in training. Set "
                "robotwin.require_episode_instructions=false to accept that."
            )
        if not self._instruction_degraded_logged:
            logger.warning(
                "%s. Falling back to the task name for EVERY episode: the policy "
                "is conditioned on this text, so results are not comparable with "
                "a run that had real instructions.",
                reason,
            )
            self._instruction_degraded_logged = True
        return self._task_name.replace("_", " ")

    def _encode_model_obs(self, raw_obs: dict) -> dict:
        obs = encode_robotwin_obs(raw_obs)
        data_obj = RobotStateActionData(
            dof_config=self._dof_config,
            agent_pos_config=self._agent_pos_config,
            predict_action_keys=self._predict_action_keys,
        )
        if self._control_mode == "joint":
            self._save_joint_state(data_obj, raw_obs, obs)
        elif self._control_mode == "ee":
            self._save_ee_state(data_obj, raw_obs)
        else:
            raise ValueError(f"Unknown robotwin control_mode={self._control_mode!r}")

        data_obj.dof_mask = self._get_dof_mask()
        self._state_data = data_obj
        self._last_obs = raw_obs
        return {
            "face_view": obs["face_view"],
            "left_wrist_view": obs["left_wrist_view"],
            "right_wrist_view": obs["right_wrist_view"],
            "proprio": np.asarray(data_obj.agent_pos[0], dtype=np.float32),
            # The flattened proprio row cannot say which fields this rig set:
            # the container zero-fills the ones it did not (head/height/velocity,
            # and the joint or ee half the control mode does not use), which is
            # indistinguishable from an observed zero. Ship the mask alongside
            # it so the adapter can rebuild agent_pos_mask instead of declaring
            # every field observed.
            "proprio_mask": np.asarray(data_obj.agent_pos_mask[0], dtype=np.float32),
        }

    def _save_joint_state(
        self, data_obj: RobotStateActionData, raw_obs: dict, encoded_obs: dict
    ) -> None:
        agent_pos = raw_obs.get("agent_pos", encoded_obs.get("agent_pos"))
        if agent_pos is None:
            raise ValueError("Robotwin joint mode requires agent_pos")
        agent_pos = np.asarray(agent_pos, dtype=np.float32).reshape(-1)
        data_obj.save_state_data_with_key(agent_pos[0:6][None], "follow_left_joint")
        data_obj.save_state_data_with_key(
            agent_pos[6:7][None], "follow_left_joint_gripper"
        )
        data_obj.save_state_data_with_key(agent_pos[7:13][None], "follow_right_joint")
        data_obj.save_state_data_with_key(
            agent_pos[13:14][None], "follow_right_joint_gripper"
        )

    def _save_ee_state(self, data_obj: RobotStateActionData, raw_obs: dict) -> None:
        endpose_data = raw_obs.get("endpose")
        if endpose_data is None:
            raise ValueError("Robotwin EE mode requires endpose")

        for side, robot_prefix in (("left", "follow_left"), ("right", "follow_right")):
            ee_key = f"{side}_endpose"
            gripper_key = f"{side}_gripper"
            if ee_key not in endpose_data:
                continue
            ee = np.asarray(endpose_data[ee_key], dtype=np.float32).reshape(-1)
            quat = ee[3:]
            data_obj.save_state_data_with_key(
                ee[:3][None], f"{robot_prefix}_ee_cartesian_pos"
            )
            data_obj.save_state_data_with_key(
                _quat_wxyz_to_euler_xyz(quat)[None], f"{robot_prefix}_ee_rotation"
            )
            data_obj.save_state_data_with_key(
                _quat_wxyz_to_rot6d(quat)[None], f"{robot_prefix}_ee_rotation_6D"
            )
            data_obj.save_state_data_with_key(quat[None], f"{robot_prefix}_quaternion")
            data_obj.save_state_data_with_key(
                quat[None], f"{robot_prefix}_rotation_quat"
            )
            data_obj.save_state_data_with_key(
                np.array([endpose_data[gripper_key]], dtype=np.float32)[None],
                f"{robot_prefix}_gripper",
            )

    def _get_dof_mask(self) -> np.ndarray:
        total_dof = sum(int(v) for v in self._dof_config.values())
        dof_mask = np.ones((1, self._action_horizon, total_dof), dtype=np.float32)
        start = 0
        for key, dof_size in self._dof_config.items():
            dof_size = int(dof_size)
            # The RoboTwin dual-arm rig has no controllable head / torso-height /
            # base, so zero those DOF groups out of the action mask; only the
            # arm + gripper DOFs are actually executed.
            if key in ("head_actions", "height", "velocity_decomposed"):
                dof_mask[:, :, start : start + dof_size] = 0
            start += dof_size
        return dof_mask

    @staticmethod
    def _as_timestep_array(value: Any, expected_dim: int) -> np.ndarray:
        if value is None:
            raise ValueError("Missing action component for Robotwin EE execution")
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None]
        if arr.shape[-1] != expected_dim:
            raise ValueError(f"Expected action dim {expected_dim}, got {arr.shape[-1]}")
        return arr

    def _get_quaternion_action(
        self, robot_state_action_data: RobotStateActionData, side: str
    ) -> np.ndarray:
        data = robot_state_action_data.data
        quat = data.get(f"action_{side}_quaternion")
        if quat is None:
            quat = data.get(f"action_{side}_rotation_quat")
        if quat is not None:
            return self._as_timestep_array(quat, 4)

        rot6d = data.get(f"action_{side}_ee_rotation_6D")
        if rot6d is None:
            rot6d_rel = data.get(f"action_{side}_ee_rotation_6D_relative")
            state_rot6d = data.get(f"state_{side}_ee_rotation_6D")
            if rot6d_rel is not None and state_rot6d is not None:
                rot6d = compose_state_and_delta_to_abs_6d(
                    np.asarray(rot6d_rel, dtype=np.float32),
                    np.asarray(state_rot6d, dtype=np.float32)[0],
                )
        if rot6d is not None:
            return np.stack(
                [_rot6d_to_quat_wxyz(row) for row in self._as_timestep_array(rot6d, 6)],
                axis=0,
            )

        euler = data.get(f"action_{side}_ee_rotation")
        if euler is None:
            raise ValueError(f"Cannot serialize {side} rotation to quaternion")
        return np.stack(
            [_euler_xyz_to_quat_wxyz(row) for row in self._as_timestep_array(euler, 3)],
            axis=0,
        )

    def _serialize_ee_actions(
        self, robot_state_action_data: RobotStateActionData
    ) -> np.ndarray:
        data = robot_state_action_data.data
        left = np.concatenate(
            [
                self._as_timestep_array(data.get("action_left_ee_cartesian_pos"), 3),
                self._get_quaternion_action(robot_state_action_data, "left"),
                self._as_timestep_array(data.get("action_left_gripper"), 1),
            ],
            axis=1,
        )
        right = np.concatenate(
            [
                self._as_timestep_array(data.get("action_right_ee_cartesian_pos"), 3),
                self._get_quaternion_action(robot_state_action_data, "right"),
                self._as_timestep_array(data.get("action_right_gripper"), 1),
            ],
            axis=1,
        )
        return np.concatenate([left, right], axis=1)

    def _close_task_env(self, clear_cache: bool = False) -> None:
        try:
            self._task_env.close_env(clear_cache=clear_cache)
        except TypeError:
            self._task_env.close_env()
        except Exception as e:
            logger.debug("close_env failed (best-effort teardown): %r", e)
        self._episode_open = False
