"""LIBERO environment implementation.

The chunk-level API mirrors standard LIBERO rollout semantics:
- reset_episode enables rendering, sets initial state, and performs warmup steps.
- execute_chunk may skip intermediate image rendering but re-enables rendering
  before returning an observation.
"""

from __future__ import annotations

import gc
import logging
import os
import time
from typing import Optional

import numpy as np

from harrix.e2e_infer.envs.base import BaseEnv
from harrix.e2e_infer.envs.libero.steps import official_step_limit
from harrix.e2e_infer.envs.libero.codec import (
    _sanitize_task_description,
    get_rollout_frame,
)
from harrix.e2e_infer.envs.libero.sim import (
    create_libero_engine,
    find_image_observables,
    get_instruction,
    get_libero_dummy_action,
    get_task_suite,
    load_initial_states,
    pick_initial_state,
    resolve_task_info,
    set_render_enabled,
)
from harrix.e2e_infer.envs.registry import register_env
from harrix.e2e_infer.envs.rollout import EpisodeRecorder, resolve_rollout_dir
from harrix.e2e_infer.config import EvalConfig

logger = logging.getLogger(__name__)


@register_env("libero")
class LiberoEnv(BaseEnv):

    def __init__(self, cfg: EvalConfig, worker_id: int) -> None:
        self._cfg = cfg
        self._libero_cfg = cfg.env.libero
        self._worker_id = worker_id
        self._seed = cfg.env.seed
        self._task_suite_name = self._libero_cfg.task_suite_name

        # Task-suite metadata.
        self._task_suite = get_task_suite(self._task_suite_name)
        self._num_tasks = self._task_suite.n_tasks
        self._custom_initial_states = load_initial_states(
            self._libero_cfg.initial_states_path
        )

        # Robosuite engine, lazily rebuilt on task changes.
        self._libero_env = None
        self._current_task_id: Optional[int] = None
        self._rebuild_env_per_episode = self._libero_cfg.rebuild_env_per_episode

        # Render-skip state.
        self._skip_intermediate_render = self._libero_cfg.skip_intermediate_render
        self._force_render_task_ids = set(
            self._libero_cfg.force_render_task_indices or []
        )
        self._effective_skip_render = self._skip_intermediate_render
        self._image_obs: list = []
        self._render_enabled_state = False

        # Optional bit-alignment dump for debugging.
        self._bit_dump_dir = os.environ.get("WALLX_BIT_DUMP_DIR", "").strip() or None
        if self._bit_dump_dir:
            os.makedirs(self._bit_dump_dir, exist_ok=True)

        # Per-episode state consumed by execute_chunk.
        self._current_ep: Optional[tuple] = None
        self._current_task_desc: str = ""
        self._current_instruction: str = ""
        self._chunk_counter_in_ep: int = 0
        self._last_obs_for_dump: Optional[dict] = None

        rollout_dir = (self._libero_cfg.rollout_dir or "").strip()
        if not rollout_dir:
            rollout_dir = os.environ.get("WALLX_ROLLOUT_DIR", "").strip()
        if rollout_dir and os.environ.get("WALLX_DISABLE_ROLLOUT", "0") == "1":
            rollout_dir = ""
        self._rollout_dir = resolve_rollout_dir(
            rollout_dir, log_dir=cfg.runtime.log_dir
        )
        self._rollout_fps = int(self._libero_cfg.rollout_fps)
        if self._rollout_dir:
            worker_subdir = (
                f"worker{worker_id}" if cfg.runtime.num_workers > 1 else ""
            )
            self._rollout_dir = os.path.join(
                self._rollout_dir, self._task_suite_name, worker_subdir
            )
            os.makedirs(self._rollout_dir, exist_ok=True)
            logger.info("Rollout MP4 saving enabled: %s", self._rollout_dir)
        self._recorder = EpisodeRecorder(self._rollout_dir, fps=self._rollout_fps)

    # ---- BaseEnv API ----

    @classmethod
    def enumerate_episodes(cls, cfg: EvalConfig) -> list[tuple]:
        libero_cfg = cfg.env.libero
        suite = libero_cfg.task_suite_name

        if libero_cfg.task_indices is not None:
            task_indices = [int(x) for x in libero_cfg.task_indices]
        else:
            ts = get_task_suite(suite)
            task_indices = list(range(ts.n_tasks))

        eps = []
        for tid in task_indices:
            for epi in range(libero_cfg.num_trials_per_task):
                eps.append((suite, tid, epi))
        return eps

    @classmethod
    def encode_observation(cls, raw_obs: dict) -> dict:
        from harrix.e2e_infer.envs.libero.codec import encode_raw_obs

        return encode_raw_obs(raw_obs)

    @classmethod
    def max_infer_rounds(cls, cfg: EvalConfig) -> int:
        """Safety net on chunk count; the step budget is what ends an episode.

        This used to be the terminator, which made an episode's length
        ``max_infer_times x action_horizon`` -- a step budget divided by an
        assumed chunk length. The shipped 22 came from the protocol's 220 steps
        divided by 10, the action horizon of the checkpoints of the day, so a
        model with horizon 4 got 88 of its 220 steps and one with horizon 32 got
        704. Episodes now end on ``max_steps``, published at reset.
        """

        return cfg.env.libero.max_infer_times

    def _episode_step_budget(self) -> int:
        """This episode's simulator-step budget.

        ``max_steps`` overrides the protocol's per-suite value. Running shorter
        is allowed but makes the number incomparable with a published one, so
        say so rather than letting a quiet override look official.
        """

        official = official_step_limit(self._task_suite_name)
        override = self._libero_cfg.max_steps
        if override is None:
            return official
        override = int(override)
        if override < official:
            logger.warning(
                "libero.max_steps=%d is below the %s protocol budget of %d; "
                "results are not comparable with published LIBERO numbers",
                override,
                self._task_suite_name,
                official,
            )
        return override

    def reset_episode(self, ep_id: tuple) -> dict:
        suite, task_id, ep_idx = ep_id
        if suite != self._task_suite_name:
            raise ValueError(
                f"env bound to suite={self._task_suite_name}, got ep with suite={suite}"
            )

        need_rebuild = (
            self._rebuild_env_per_episode or self._current_task_id != task_id
        )
        if need_rebuild:
            self._rebuild_env(task_id)

        task_desc, default_states = resolve_task_info(self._task_suite, task_id)
        init_state = pick_initial_state(
            self._libero_cfg.initial_states_path,
            self._custom_initial_states,
            task_desc,
            default_states,
            ep_idx,
        )

        if not need_rebuild:
            self._libero_env.reset()
        obs = self._libero_env.set_init_state(init_state)
        if obs is None:
            raise RuntimeError("set_init_state returned None")

        set_render_enabled(self._image_obs, True)
        self._render_enabled_state = True

        dummy_action = get_libero_dummy_action()
        for _ in range(10):
            obs, _, _, _ = self._libero_env.step(dummy_action)

        self._current_ep = (task_id, ep_idx)
        self._current_task_desc = task_desc
        self._current_instruction = get_instruction(task_desc)
        self._chunk_counter_in_ep = 0
        self._last_obs_for_dump = obs
        self._begin_rollout_capture(obs)

        return {
            "obs": obs,
            "instruction": self._current_instruction,
            "task_desc": task_desc,
            "max_steps": self._episode_step_budget(),
        }

    def execute_chunk(self, actions: np.ndarray) -> dict:
        actions = np.asarray(actions, dtype=np.float32)
        H = actions.shape[0]

        if self._bit_dump_dir and self._current_ep is not None:
            self._dump_chunk_npz(
                (self._task_suite_name, *self._current_ep),
                self._chunk_counter_in_ep,
                self._last_obs_for_dump or {},
                actions,
            )
        self._chunk_counter_in_ep += 1

        skip_render = self._chunk_skip_render()

        # Disable rendering at the chunk start when render-skip is enabled.
        if skip_render and self._image_obs:
            if self._render_enabled_state:
                set_render_enabled(self._image_obs, False)
                self._render_enabled_state = False

        last_obs = None
        done = False
        steps = 0
        for step_idx in range(H):
            # Re-enable rendering before the final step to return a fresh image.
            if (
                skip_render
                and self._image_obs
                and step_idx == H - 1
                and not self._render_enabled_state
            ):
                set_render_enabled(self._image_obs, True)
                self._render_enabled_state = True

            action = actions[step_idx].reshape(-1)
            obs, _, done_flag, _ = self._libero_env.step(action)
            last_obs = obs
            steps += 1
            self._append_rollout_frame(obs)
            if bool(done_flag):
                done = True
                # Do not add an extra simulator step on early success; just make
                # sure future rendering is enabled.
                if (
                    skip_render
                    and self._image_obs
                    and not self._render_enabled_state
                ):
                    set_render_enabled(self._image_obs, True)
                    self._render_enabled_state = True
                break

        self._last_obs_for_dump = last_obs
        return {"obs": last_obs, "done": done, "steps": steps}

    def shutdown(self) -> None:
        if self._libero_env is not None:
            try:
                self._libero_env.close()
            except Exception:
                pass
            self._libero_env = None

    def finalize_episode(self, success: bool) -> None:
        self._save_episode_rollout(success)

    def _chunk_skip_render(self) -> bool:
        return self._effective_skip_render and self._rollout_dir is None

    def _begin_rollout_capture(self, obs: Optional[dict]) -> None:
        if not self._recorder.enabled or obs is None or self._current_ep is None:
            return
        # Capture is not passive here: recording forces the rendering this env
        # would otherwise skip between chunks.
        if self._image_obs and not self._render_enabled_state:
            set_render_enabled(self._image_obs, True)
            self._render_enabled_state = True
        task_id, ep_idx = self._current_ep
        slug = _sanitize_task_description(self._current_task_desc)
        self._recorder.begin(f"task{task_id}_ep{ep_idx}--{slug}")
        self._recorder.add(get_rollout_frame(obs))

    def _append_rollout_frame(self, obs: Optional[dict]) -> None:
        if obs is not None:
            self._recorder.add(get_rollout_frame(obs))

    def _save_episode_rollout(self, success: bool) -> None:
        self._recorder.end(success=success)

    # ---- episode-level rollout override ----

    # ---- internals ----

    def _rebuild_env(self, task_id: int) -> None:
        if self._libero_env is not None:
            try:
                self._libero_env.close()
            except Exception:
                pass
            self._libero_env = None
            gc.collect()

        self._libero_env = create_libero_engine(
            task_id=task_id,
            task_suite_name=self._task_suite_name,
            resolution=256,
            seed=self._seed,
        )
        self._current_task_id = task_id
        self._image_obs = find_image_observables(self._libero_env)
        self._effective_skip_render = (
            self._skip_intermediate_render
            and task_id not in self._force_render_task_ids
        )

    def _dump_chunk_npz(
        self, ep_id, chunk_idx: int, raw_obs: dict, chunk_actions: np.ndarray
    ) -> None:
        _, task_id, ep_idx = ep_id
        path = os.path.join(
            self._bit_dump_dir, f"t{task_id}_ep{ep_idx}_c{chunk_idx}.npz"
        )
        fields = {"action_chunk": np.asarray(chunk_actions, dtype=np.float32)}
        for k in (
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "agentview_image",
            "robot0_eye_in_hand_image",
        ):
            v = raw_obs.get(k)
            if v is not None:
                fields[k] = np.asarray(v)
        np.savez_compressed(path, **fields)
