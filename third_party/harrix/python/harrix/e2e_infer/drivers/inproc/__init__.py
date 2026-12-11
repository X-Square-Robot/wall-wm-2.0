"""In-process driver: DirectModelHandle + N x SubprocEnvHandle.

The model lives in the driver process while simulator envs live in subprocesses.
Evaluation proceeds in chunk-level lockstep:
    1. Seed the driver process and construct the model handle.
    2. Start one subprocess env handle per worker.
    3. Claim a task-local frame from JobState.
    4. Reset envs, batch active observations, run model.predict_batch, then
       fan out action chunks to env subprocesses.
    5. Complete all episodes in the frame and move to the next frame.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
import sys
import time
import traceback

from harrix.e2e_infer.config import EvalConfig
from harrix.e2e_infer.drivers.inproc.env_handle import DirectEnvHandle, SubprocEnvHandle
from harrix.e2e_infer.drivers.inproc.model_handle import DirectModelHandle
from harrix.e2e_infer.drivers.job_state import JobState
from harrix.utils.robotwin_paths import prepare_robotwin_import_context

logger = logging.getLogger(__name__)


@contextmanager
def _model_construction_cwd(cfg: EvalConfig):
    """Keep model-side incidental files out of a read-only RoboTwin tree."""
    if cfg.env.type != "robotwin":
        yield
        return

    previous_cwd = os.getcwd()
    os.makedirs(cfg.runtime.log_dir, exist_ok=True)
    os.chdir(cfg.runtime.log_dir)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


def run(cfg: EvalConfig) -> int:
    from harrix.utils.seed import set_seed_everywhere

    # Resolve the output dir up front: the robotwin branch below may chdir into
    # the RoboTwin tree, after which a relative log_dir would resolve against the
    # wrong directory.
    cfg.runtime.log_dir = os.path.abspath(cfg.runtime.log_dir)

    if cfg.env.type == "robotwin":
        robotwin_path = cfg.env.robotwin.robotwin_path or os.environ.get(
            "ROBOTWIN_PATH", ""
        )
        if robotwin_path:
            prepare_robotwin_import_context(robotwin_path)
        import envs  # noqa: F401  match vanilla Robotwin import order before CUDA

    import harrix.e2e_infer.envs  # noqa: F401  trigger env register
    import harrix.e2e_infer.adapters  # noqa: F401  trigger adapter register
    from harrix.e2e_infer.envs.registry import enumerate_episodes_for

    # 1) Seed the driver process.
    set_seed_everywhere(cfg.env.seed)

    # 2) Build DirectModelHandle; the model is loaded in the driver process.
    logger.info("Constructing DirectModelHandle in the driver process")
    t_model = time.time()
    with _model_construction_cwd(cfg):
        model_handle = DirectModelHandle(cfg)
    logger.info("Model loaded in %.1fs", time.time() - t_model)

    # 3) Start env handles: inline in the driver process (DirectEnvHandle) or in
    #    spawned subprocesses (SubprocEnvHandle).
    env_handle_cls = DirectEnvHandle if cfg.runtime.inline_env else SubprocEnvHandle
    logger.info(
        "Starting %s %s(s)", cfg.runtime.num_workers, env_handle_cls.__name__
    )
    env_handles = [
        env_handle_cls(cfg, worker_id=i) for i in range(cfg.runtime.num_workers)
    ]
    completed_ok = False

    # 4) JobState in FIFO mode: a worker claims the next pending episode the
    #    instant it finishes, so the inference batch stays full (continuous
    #    batching) instead of collapsing onto the slowest episode of a lockstep
    #    frame. This is what makes batched inference actually pay off.
    os.makedirs(cfg.runtime.log_dir, exist_ok=True)
    log_path = os.path.join(cfg.runtime.log_dir, "state.jsonl")
    report_path = os.path.join(cfg.runtime.log_dir, "report.json")
    episodes = enumerate_episodes_for(cfg)
    logger.info("env.type=%r; scheduled %s episodes", cfg.env.type, len(episodes))
    state = JobState(episodes, log_path)

    try:
        # 5) Continuous-batching main loop.
        t0 = time.time()
        _run_continuous(state, model_handle, env_handles, cfg)

        elapsed = time.time() - t0
        logger.info(
            "All episodes finished in %.1fs (%.1f min)", elapsed, elapsed / 60
        )

        state.dump_final(report_path)
        with open(report_path) as f:
            report = json.load(f)
        overall = report["overall"]
        logger.info(
            "attempted=%s, successes=%s, success_rate=%.2f%%, failed=%s",
            overall["attempted"],
            overall["successes"],
            overall["success_rate"] * 100,
            overall["failed"],
        )
        logger.info("Report: %s", report_path)
        logger.info("State log: %s", log_path)
        # Exit non-zero when any episode errored (crash/infra), so an
        # orchestrator can distinguish a degraded shard from a genuinely low
        # score. Plain task failures (completed, success=False) keep exit 0.
        exit_code = 0 if overall["failed"] == 0 else 1
        completed_ok = True
    except BaseException:
        # Whatever ended the run, the episodes that did finish are worth more
        # than nothing: without this the operator gets a traceback and an empty
        # output directory after hours of GPU time, and cannot tell which
        # episodes had already been scored.
        logger.exception("evaluation aborted; writing the partial report")
        try:
            state.dump_final(report_path)
            logger.error("Partial report: %s", report_path)
            logger.error("State log: %s", log_path)
        except Exception as dump_error:
            logger.error("could not write the partial report: %s", dump_error)
        raise
    finally:
        # robotwin inline env: SAPIEN/torch teardown can hang on a normal exit,
        # so once results are flushed force a hard process exit, propagating the
        # result-derived code rather than an unconditional 0.
        if completed_ok and cfg.env.type == "robotwin" and cfg.runtime.inline_env:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)
        for h in env_handles:
            h.shutdown()
        model_handle.shutdown()
    # Reached only when the robotwin hard-exit above did not fire.
    return exit_code


def _run_continuous(
    state: JobState,
    model_handle: DirectModelHandle,
    env_handles: list,
    cfg: EvalConfig,
) -> None:
    """Continuous-batching scheduler.

    Every env worker is kept busy: the instant a worker finishes its episode it
    claims the next pending one, so the inference batch stays ~num_workers wide
    until the queue drains. This is the key difference from the old lockstep
    frame path, whose batch collapsed to 1 whenever one episode outran the rest.

    A just-finished worker's reset (submit_reset) is issued *before* the active
    batch and its completion is collected *after* the batch's predict+execute, so
    the expensive expert-filter reset overlaps inference instead of stalling it.

    Requires the env to accept episodes of different tasks across resets when the
    schedule mixes tasks (see RoboTwinRobotEnv multi-task support).
    """
    from harrix.e2e_infer.envs.registry import encode_observation_for, max_infer_rounds_for

    n = len(env_handles)
    max_rounds = max_infer_rounds_for(cfg)

    def _blank():
        return {
            "ep": None, "obs": None, "instr": "", "steps": 0, "rounds": 0,
            "task_desc": "", "phase": "idle", "max_steps": None,
        }

    W = [_blank() for _ in range(n)]
    t_last = time.time()
    done_count = 0

    def _finish(i: int, success: bool, error: BaseException | None = None) -> None:
        nonlocal done_count
        w = W[i]
        # Let the env finalize the just-finished episode (e.g. save a rollout
        # MP4). No-op unless rollout capture is enabled. Run it for errored
        # episodes too: the recording of the run that crashed is the one worth
        # watching, and skipping it dropped exactly those. The env may itself be
        # broken at this point, so failure here only warns.
        try:
            env_handles[i].submit_finalize_episode(success)
            env_handles[i].wait_finalize_episode()
        except Exception as exc:
            logger.warning("finalize_episode failed for worker %d: %s", i, exc)
        res = {"success": bool(success), "steps": w["steps"], "task_desc": w["task_desc"]}
        if error is not None:
            # Envs chain the real fault onto a summary message
            # (``raise RuntimeError(...) from last_error``), so recording only
            # str(error) throws the diagnosis away: "N seed tries" says nothing
            # about why all N failed. format_exception walks __cause__, so the
            # state log carries the chain a reader needs.
            detail = "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            )
            res["_error"] = str(error)
            logger.error(
                "episode %s failed on worker %d: %s\n%s",
                w["ep"],
                i,
                error,
                detail,
            )
            state.fail(w["ep"], str(error), traceback_text=detail)
        else:
            state.complete(w["ep"], res)
        W[i] = _blank()
        done_count += 1

    while True:
        # (a) Refill idle workers from the queue; submit resets async so they
        #     overlap the active batch below.
        for i in range(n):
            if W[i]["phase"] != "idle":
                continue
            ep = state.claim(i)
            if ep is None:
                continue
            W[i]["ep"] = ep
            try:
                env_handles[i].submit_reset(tuple(ep))
                W[i]["phase"] = "resetting"
            except Exception as e:
                _finish(i, False, e)

        # (b) Batch all active workers and advance each one chunk.
        active = [i for i in range(n) if W[i]["phase"] == "active"]
        # Encoding and submitting are per-worker faults: one episode's bad
        # observation or failed step must not take down the other workers'
        # episodes or the report. Only wait_execute_chunk used to be guarded,
        # which is the wrong one under inline_env -- DirectEnvHandle runs the env
        # inside submit, so that is where a simulator fault actually surfaces.
        payloads, encoded = [], []
        for i in active:
            try:
                payloads.append(
                    {
                        "observation": encode_observation_for(cfg, W[i]["obs"]),
                        "instruction": W[i]["instr"],
                        "noise": None,
                    }
                )
                encoded.append(i)
            except Exception as e:
                _finish(i, False, e)
        # Gate on `encoded`, not `active`: if every active worker just failed to
        # encode they are idle again, and (c) below still has to run or the loop
        # stalls with the queue undrained.
        if encoded:
            # predict_batch stays unguarded on purpose: the model is shared, so
            # its failure belongs to no single episode and should stop the run --
            # run() still writes the report on the way out.
            chunks = model_handle.predict_batch(payloads)
            submitted = []
            for k, i in enumerate(encoded):
                try:
                    env_handles[i].submit_execute_chunk(chunks[k])
                    submitted.append(i)
                except Exception as e:
                    _finish(i, False, e)
            for i in submitted:
                try:
                    r = env_handles[i].wait_execute_chunk()
                except Exception as e:
                    _finish(i, False, e)
                    continue
                W[i]["obs"] = r["obs"]
                W[i]["steps"] += r["steps"]
                W[i]["rounds"] += 1
                if r["done"]:
                    _finish(i, True)
                elif (
                    W[i]["max_steps"] is not None
                    and W[i]["steps"] >= W[i]["max_steps"]
                ):
                    # The env published a step budget for this episode; stop on
                    # the quantity the env actually meters.
                    _finish(i, False)
                elif W[i]["rounds"] >= max_rounds:
                    # Reaching the chunk cap while a step budget is open means
                    # the cap, not the benchmark's deadline, ended the episode.
                    # That is the failure this budget exists to prevent, so say
                    # so instead of recording a plain miss.
                    if W[i]["max_steps"] is not None:
                        logger.warning(
                            "episode %s hit the chunk cap (%d rounds, %d/%d "
                            "steps): raise robotwin.max_infer_times or the "
                            "episode is being cut short of its step budget",
                            W[i]["ep"],
                            max_rounds,
                            W[i]["steps"],
                            W[i]["max_steps"],
                        )
                    _finish(i, False)  # hit the chunk cap: unsuccessful

        # (c) Collect the resets from (a); they overlapped the batch in (b).
        for i in range(n):
            if W[i]["phase"] != "resetting":
                continue
            try:
                init = env_handles[i].wait_reset()
                W[i].update(
                    obs=init["obs"], instr=init["instruction"],
                    task_desc=init.get("task_desc", ""),
                    max_steps=init.get("max_steps"),
                    phase="active", steps=0, rounds=0,
                )
            except Exception as e:
                _finish(i, False, e)

        now = time.time()
        if now - t_last >= 30.0:
            in_flight = sum(1 for i in range(n) if W[i]["phase"] != "idle")
            logger.info(
                "continuous: batch=%s in_flight=%s done=%s %s",
                len(active), in_flight, done_count, state.progress(),
            )
            t_last = now

        # (d) Done when nothing is in flight and the queue is drained.
        if not any(W[i]["phase"] != "idle" for i in range(n)) and state.is_drained():
            break
