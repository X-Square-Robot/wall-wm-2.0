"""Per-frame reward derivation for RL episodes (dense human reward + snap-to-release).

The robot image already supports the dense human-reward scheme: the operator
presses "reward +1" once per stacked block (up to a max), and a failure press
sets the reward to -1 and ends the episode. application broadcasts the *cumulative*
count on ``/current_reward`` every 20 ms ("<n>/<max>"), so after repack the
episode JSON carries a **per-frame cumulative step** in
``reward.human_given.rewards`` (e.g. ``[0,0,1,1,2,...,8]`` or a failure tail of
``-1``). There is no need to split an episode into multiple critical sections /
auto-switch the policy — the dense signal carries the credit directly.

This module turns that cumulative step into the per-frame **immediate** reward a
TD3 transition needs, and corrects the operator's keypress latency by snapping
reward changes on the raw/global JSON timeline before mapping them back to kept
frames. The current heuristic uses the right-gripper position rising edge
plus 0.2s, with ``follow_right_position[1] > 0.1`` as a hard critical-section
gate. Positive rewards can use the earliest critical release in a raw reward
interval when the human keypress is delayed by more than 8s; negative rewards use
only the nearest prior critical release within 8s and otherwise stay on the raw
-1 frame.

Pure / numpy-only so it is unit-testable without the base policy, GPU, or repack.
The consuming layer is ``rl_data_source.read_episode_raw`` (it alone has both the
per-frame gripper signal and the kept-frame index mapping).
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Any, Optional

import numpy as np

DEFAULT_RATE_HZ = 30.0  # repack aligns all topics to the camera clock (~30 fps)
FAILURE_SENTINEL = -1.0  # application SetAccumulatedReward(-1) on operator failure

_SNAP_BACK_S = 8.0
_SNAP_FWD_S = 0.5
_CRITICAL_Y_MIN = 0.1
_SNAP_MIN_RELEASE_SEPARATION_S = 2.0

# Legacy constants retained for callers/tests that import this module directly.
_HOLD_HI = 0.25
_OPEN_THR = 0.30
_EFF_HOLD_HI = -0.8
_EFF_OPEN_THR = -0.3
_MIN_HOLD_S = 0.4
_OPEN_PERSIST_S = 0.2
_GAP_S = 0.15


def extract_cumulative_rewards(
    ep_json: dict[str, Any], kept_global_indices: list[int]
) -> Optional[np.ndarray]:
    """Read the per-frame cumulative reward and re-index onto the kept frames.

    Returns a ``(T,)`` float array (T = len(kept_global_indices)) of the cumulative
    reward at each kept frame, forward-filling ``None`` gaps (a None frame just
    means no ``/current_reward`` message landed within the alignment threshold —
    the cumulative value is unchanged). Leading None → 0. Returns ``None`` when the
    episode has no human reward array at all (caller falls back to binary terminal).
    """
    human = (ep_json.get("reward", {}) or {}).get("human_given", {}) or {}
    rewards = human.get("rewards")
    if not rewards:
        return None
    n_global = len(rewards)
    out = np.zeros(len(kept_global_indices), dtype=np.float32)
    last = 0.0
    seen = False
    # forward-fill over the GLOBAL frame axis, then sample at kept indices, so a
    # kept frame between two keypresses still gets the correct standing cumulative.
    global_ff = np.zeros(n_global, dtype=np.float32)
    for gi in range(n_global):
        v = rewards[gi]
        if v is not None:
            last = float(v)
            seen = True
        global_ff[gi] = last if seen else 0.0
    for i, gi in enumerate(kept_global_indices):
        out[i] = global_ff[gi] if 0 <= gi < n_global else (out[i - 1] if i else 0.0)
    return out


def cumulative_to_immediate(cum: np.ndarray) -> tuple[np.ndarray, Optional[int]]:
    """Cumulative reward step → per-frame immediate reward.

    Normal frames: ``immediate[i] = cum[i] - cum[i-1]`` (0 or +1 per block).
    Failure: application overwrites the cumulative with the -1 sentinel, so a frame
    whose cumulative is negative is the failure — its immediate reward is the raw
    sentinel (-1), it is the terminal, and everything after it is zeroed.
    Returns ``(immediate, fail_frame)`` where ``fail_frame`` is None on success.
    """
    T = len(cum)
    immediate = np.zeros(T, dtype=np.float32)
    fail_frame: Optional[int] = None
    prev = 0.0
    for i in range(T):
        if cum[i] < 0:  # -1 sentinel
            immediate[i] = FAILURE_SENTINEL
            fail_frame = i
            break
        immediate[i] = cum[i] - prev
        prev = cum[i]
    return immediate, fail_frame


def _human_rewards(ep_json: dict[str, Any]) -> list[Any] | None:
    reward_obj = ep_json.get("reward", {})
    if isinstance(reward_obj, dict):
        for key in ("human_given", "default", "reward"):
            value = reward_obj.get(key)
            if isinstance(value, dict) and isinstance(value.get("rewards"), list):
                return value["rewards"]
        for value in reward_obj.values():
            if isinstance(value, dict) and isinstance(value.get("rewards"), list):
                return value["rewards"]
    if isinstance(reward_obj, list):
        return reward_obj
    return None


def _raw_reward_events(rewards: list[Any]) -> list[dict[str, float | int | str]]:
    events: list[dict[str, float | int | str]] = []
    last = 0.0
    for idx, value in enumerate(rewards):
        if value is None:
            continue
        try:
            cur = float(value)
        except (TypeError, ValueError):
            continue
        if cur > last:
            events.append({"frame": idx, "value": cur - last, "type": "pos"})
        elif cur < last and cur < 0:
            events.append({"frame": idx, "value": FAILURE_SENTINEL, "type": "neg"})
            break
        last = cur
    return events


def _moving_average(values: np.ndarray, window: int = 5) -> np.ndarray:
    if values.size == 0 or window <= 1:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window, dtype=np.float32) / window, mode="valid")


def _right_gripper_position(ep_json: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [
            float(frame.get("follow_right_gripper", 0.0))
            for frame in ep_json.get("data", [])
        ],
        dtype=np.float32,
    )


def _right_position_y(ep_json: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [
            float((frame.get("follow_right_position") or [np.nan, np.nan, np.nan])[1])
            for frame in ep_json.get("data", [])
        ],
        dtype=np.float32,
    )


def _position_release_candidates(
    gripper: np.ndarray,
    start: int,
    end: int,
    rate_hz: float,
) -> list[dict[str, float | int]]:
    """Find right-gripper opening rising edges in a raw/global interval.

    The reward frame is the detected rising edge plus 0.2s. The later peak only
    confirms a real opening wave and is not used as the reward timestamp.
    """
    n = len(gripper)
    start = max(0, int(start))
    end = min(n, int(end))
    if end - start < 15:
        return []

    hold_frames = max(4, int(round(0.25 * rate_hz)))
    search_frames = max(12, int(round(0.9 * rate_hz)))
    persist_frames = max(3, int(round(0.10 * rate_hz)))
    skip_frames = max(8, int(round(0.25 * rate_hz)))
    offset_frames = max(1, int(round(0.20 * rate_hz)))
    pre_start = max(0, start - int(round(0.3 * rate_hz)))

    smoothed = _moving_average(np.asarray(gripper[pre_start:end], dtype=np.float32), 5)
    local_start = start - pre_start
    i = max(hold_frames, local_start)
    candidates: list[dict[str, float | int]] = []

    while i < len(smoothed) - persist_frames:
        prev = smoothed[i - hold_frames : i]
        baseline = float(np.median(prev))
        stable_span = float(np.max(prev) - np.min(prev))
        if stable_span > 0.03:
            i += 1
            continue

        future_end = min(len(smoothed), i + search_frames)
        future = smoothed[i:future_end]
        if len(future) < 5:
            break

        peak_rel = int(np.argmax(future))
        peak = float(future[peak_rel])
        opening_delta = peak - baseline
        if opening_delta < 0.045:
            i += 1
            continue

        edge_delta = max(0.012, 0.20 * opening_delta)
        edge_local: int | None = None
        threshold = baseline + edge_delta
        for j in range(i, i + peak_rel + 1):
            if smoothed[j] >= threshold:
                persist_end = min(len(smoothed), j + persist_frames)
                if np.mean(smoothed[j:persist_end] >= threshold) >= 0.6:
                    edge_local = j
                    break
        if edge_local is None:
            i += 1
            continue

        edge_frame = pre_start + edge_local
        frame = min(n - 1, edge_frame + offset_frames)
        if frame >= start:
            candidates.append(
                {
                    "frame": frame,
                    "edge_frame": edge_frame,
                    "peak_frame": pre_start + i + peak_rel,
                    "opening_delta": opening_delta,
                }
            )
        i = max(edge_local + persist_frames + skip_frames, i + 1)
    return candidates


def _snap_raw_events(
    raw_events: list[dict[str, float | int | str]],
    gripper: np.ndarray,
    critical_y: np.ndarray | None,
    rate_hz: float,
    critical_y_min: float,
) -> dict[int, int]:
    """Snap raw/global reward events to release frames under the release-edge heuristic.

    All release candidates must satisfy the critical-section gate
    ``follow_right_position[1] > critical_y_min``. Positive rewards use the
    nearest prior critical release when it is within 8s, but can fall back to the
    earliest critical release in the raw reward interval for heavily delayed
    operator keypresses. Negative rewards only use the nearest prior critical
    release within 8s; otherwise the raw -1 frame is kept.
    """
    fwd = int(round(_SNAP_FWD_S * rate_hz))
    recent_window = int(round(_SNAP_BACK_S * rate_hz))
    min_release_gap = int(round(_SNAP_MIN_RELEASE_SEPARATION_S * rate_hz))
    out: dict[int, int] = {}
    prev_snap = -1

    def critical_pool(
        pool: list[dict[str, float | int]]
    ) -> list[dict[str, float | int]]:
        if critical_y is None or len(critical_y) == 0:
            return []
        return [
            cand
            for cand in pool
            if 0 <= int(cand["frame"]) < len(critical_y)
            and float(critical_y[int(cand["frame"])]) > critical_y_min
        ]

    for idx, event in enumerate(raw_events):
        event_frame = int(event["frame"])
        start = 0 if idx == 0 else int(raw_events[idx - 1]["frame"]) + 1
        raw_candidates = [
            cand
            for cand in _position_release_candidates(
                gripper, start, event_frame + fwd, rate_hz
            )
            if int(cand["frame"]) > prev_snap + min_release_gap
            and int(cand["frame"]) <= event_frame + fwd
        ]
        candidates = critical_pool(raw_candidates)
        is_negative = str(event["type"]) == "neg"
        before = [cand for cand in candidates if int(cand["frame"]) <= event_frame]

        if is_negative:
            recent = [
                cand
                for cand in before
                if event_frame - int(cand["frame"]) <= recent_window
            ]
            if recent:
                chosen = int(max(recent, key=lambda cand: int(cand["frame"]))["frame"])
            else:
                chosen = event_frame
        elif before:
            recent = [
                cand
                for cand in before
                if event_frame - int(cand["frame"]) <= recent_window
            ]
            pool = recent if recent else before
            if recent:
                chosen = int(max(pool, key=lambda cand: int(cand["frame"]))["frame"])
            else:
                chosen = int(pool[0]["frame"])
        elif candidates:
            chosen = int(min(candidates, key=lambda cand: int(cand["frame"]))["frame"])
        else:
            chosen = event_frame
        out[event_frame] = chosen
        prev_snap = chosen
    return out


def _nearest_kept_index(global_frame: int, kept_global_indices: list[int]) -> int:
    if not kept_global_indices:
        raise ValueError("kept_global_indices must be non-empty")
    pos = bisect_left(kept_global_indices, global_frame)
    if pos <= 0:
        return 0
    if pos >= len(kept_global_indices):
        return len(kept_global_indices) - 1
    before = kept_global_indices[pos - 1]
    after = kept_global_indices[pos]
    return pos - 1 if abs(global_frame - before) <= abs(after - global_frame) else pos


def detect_release_frames(
    gripper_signal: np.ndarray,
    rate_hz: float = DEFAULT_RATE_HZ,
    hold_hi: float = _HOLD_HI,
    open_thr: float = _OPEN_THR,
) -> list[int]:
    """Block-release instants = right gripper opening (rise edge of a grasp signal).

    Generic over the grasp signal: works on the gripper **position** (holding ≈ low,
    open ≈ high; default ``hold_hi``/``open_thr``) or on the gripper **effort/torque**
    (holding ≈ strongly negative, released ≈ ~0; pass ``_EFF_HOLD_HI``/``_EFF_OPEN_THR``).
    Both share the same shape: hold = signal below ``hold_hi``, release = signal rises
    past ``open_thr``.

    A release is the frame where, after a confirmed hold (signal < ``hold_hi`` for
    ≥ _MIN_HOLD_S), the signal rises past ``open_thr`` and the opening persists for
    ≥ _OPEN_PERSIST_S (the persist check rejects in-hold jitter).
    """
    n = len(gripper_signal)
    hold_fr = max(1, int(round(_MIN_HOLD_S * rate_hz)))
    open_fr = max(1, int(round(_OPEN_PERSIST_S * rate_hz)))
    gap_fr = max(1, int(round(_GAP_S * rate_hz)))
    releases: list[int] = []
    hold_cnt = 0
    bad = 0
    in_hold = False
    for i in range(n):
        p = float(gripper_signal[i])
        if p < hold_hi:
            hold_cnt += 1
            bad = 0
            if hold_cnt >= hold_fr:
                in_hold = True
        else:
            bad += 1
            if bad > gap_fr:
                hold_cnt = 0
            if in_hold and p > open_thr:
                # confirm the opening persists (not a transient jitter spike)
                end = min(n, i + open_fr)
                if np.mean(gripper_signal[i:end] > open_thr) >= 0.6:
                    releases.append(i)
                    in_hold = False
                    hold_cnt = 0
    return releases


def _detect_releases_auto(
    synthetic_frames: list[dict[str, Any]], rate_hz: float = DEFAULT_RATE_HZ
) -> list[int]:
    """Detect block-release frames, preferring the gripper **effort** signal.

    Effort (``follow_right_gripper_effort`` = repack ``joint_cur[6]``, DM-motor torque)
    is a cleaner bimodal grasp/release signal than the position command. Used when the
    episode actually carries a torque load (some frame's effort below ``_EFF_HOLD_HI``);
    otherwise falls back to the position signal (``follow_right_gripper``) so legacy
    episodes (6-dim joint_cur, no gripper effort) and any all-zero-effort stream still
    snap.
    """
    if any("follow_right_gripper_effort" in f for f in synthetic_frames):
        eff = np.array(
            [float(f.get("follow_right_gripper_effort", 0.0)) for f in synthetic_frames],
            dtype=np.float32,
        )
        if eff.size and float(eff.min()) < _EFF_HOLD_HI:  # a real grasp load is present
            return detect_release_frames(
                eff, rate_hz, hold_hi=_EFF_HOLD_HI, open_thr=_EFF_OPEN_THR
            )
    pos = np.array(
        [float(f.get("follow_right_gripper", 0.0)) for f in synthetic_frames],
        dtype=np.float32,
    )
    return detect_release_frames(pos, rate_hz)


def snap_event_frames(
    event_frames: list[int],
    release_frames: list[int],
    rate_hz: float = DEFAULT_RATE_HZ,
) -> dict[int, int]:
    """Map each reward-event frame to the nearest preceding block-release frame.

    The operator presses +1 *after* the block is placed, so the keypress frame
    lags the true release. For each event we pick the release in
    ``[event - _SNAP_BACK_S, event + _SNAP_FWD_S]`` closest to the event,
    preferring one at/before it. No release in window → keep the event frame
    (fail-safe; never moves a reward far from where it was given).
    """
    back = int(round(_SNAP_BACK_S * rate_hz))
    fwd = int(round(_SNAP_FWD_S * rate_hz))
    rels = sorted(release_frames)
    out: dict[int, int] = {}
    for e in event_frames:
        cands = [r for r in rels if (e - back) <= r <= (e + fwd)]
        out[e] = min(cands, key=lambda r: (abs(r - e), r > e)) if cands else e
    return out


def build_reward_done(
    ep_json: dict[str, Any],
    synthetic_frames: list[dict[str, Any]],
    kept_global_indices: list[int],
    rate_hz: float = DEFAULT_RATE_HZ,
    failure_penalty: float = 1.0,
    snap: bool = True,
    tail_s: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build per-frame immediate reward + done + valid_end for a kept-frame episode.

    ``synthetic_frames`` are the kept frames from ``build_synthetic_frames`` (each
    carries ``follow_right_gripper``); ``kept_global_indices`` maps each to its
    global ``data`` index (for sampling the cumulative reward). Returns:
      - ``reward``  (T,) float32 immediate reward (dense +1 per placed block,
        -failure_penalty on the failing block), snapped to the release instant.
      - ``done``    (T,) bool, terminal at the failure frame, else at the last frame.
      - ``valid_end`` int: inclusive last frame to keep (last reward event + a short
        tail, or the failure frame). Caller truncates all arrays to valid_end+1 so
        post-episode noise frames are dropped (replaces the old find_true_end which
        wrongly cut at the *first* reward — fatal for multi-block dense reward).

    Falls back to a single binary terminal reward (legacy) if the episode has no
    per-frame human reward array.
    """
    T = len(synthetic_frames)
    reward = np.zeros(T, dtype=np.float32)
    done = np.zeros(T, dtype=np.bool_)
    if T == 0:
        return reward, done, -1

    rewards = _human_rewards(ep_json)
    if not rewards:
        # legacy fallback: binary terminal on the last frame
        val = 0.0
        raw = ep_json.get("current_reward")
        if raw is not None:
            try:
                val = 1.0 if float(str(raw).split("/")[0]) > 0 else 0.0
            except (ValueError, IndexError):
                val = 0.0
        reward[-1] = val
        done[-1] = True
        return reward, done, T - 1

    raw_events = _raw_reward_events(rewards)
    if not raw_events:
        done[-1] = True
        return reward, done, T - 1

    if snap:
        raw_to_snap = _snap_raw_events(
            raw_events,
            _right_gripper_position(ep_json),
            _right_position_y(ep_json),
            rate_hz,
            _CRITICAL_Y_MIN,
        )
    else:
        raw_to_snap = {int(event["frame"]): int(event["frame"]) for event in raw_events}

    last_event = 0
    fail_kept: int | None = None
    for event in raw_events:
        raw_frame = int(event["frame"])
        snapped_global = raw_to_snap[raw_frame]
        kept_idx = _nearest_kept_index(snapped_global, kept_global_indices)
        val = float(event["value"])
        if str(event["type"]) == "neg":
            val = -float(failure_penalty)
            fail_kept = kept_idx
        reward[kept_idx] += val
        last_event = max(last_event, kept_idx)

    if fail_kept is not None:
        done[fail_kept] = True
        valid_end = min(T - 1, fail_kept + int(round(tail_s * rate_hz)))
    else:
        valid_end = min(T - 1, last_event + int(round(tail_s * rate_hz)))
        done[valid_end] = True
    return reward, done, valid_end
