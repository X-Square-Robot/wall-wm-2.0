"""Pure helpers for parsing per-episode phase segmentation from file_list.

The ``file_list`` field in a repacked episode JSON encodes how each contiguous
segment of frames was produced::

    {"0:infer": "0 100", "1:takeover": "100 150", "2:infer": "150 200"}

Keys have the form ``"<idx>:<mode>"``; values are ``"<start_frame> <end_frame>"``.
Modes are normalised to exactly two values: ``"infer"`` (model-generated actions
live in ``model_cmd``) and ``"takeover"`` (human-override; actions come from
``master``).

Typical usage::

    raw_ep = json.loads(Path(ep_json_path).read_text())
    phases = parse_phases(raw_ep)
    for start, end, mode in phases:
        frames = raw_ep["data"][start:end]
        ...
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from x2robot_dataset_v2.processors.action.rotation import RotationConverter


CONTROL_PROFILES = {"teleop_only", "inference_only", "mixed", "unknown"}


def parse_phases(episode_json: dict[str, Any]) -> list[tuple[int, int, str]]:
    """Parse phase segmentation from an episode JSON dict.

    Parameters
    ----------
    episode_json:
        Full episode dict as loaded from a repacked ``.json`` file.
        Expected keys: ``"file_list"`` (dict), ``"total"`` (int), ``"data"`` (list).

    Returns
    -------
    list of ``(start, end, mode)`` tuples sorted by ``start``, where:
      - ``start``, ``end`` are frame indices (half-open interval ``[start, end)``).
      - ``mode`` is ``"infer"`` or ``"takeover"``.

    Fallback (empty or missing ``file_list``):
        Returns a single ``[(0, total, "infer")]`` phase.  Downstream frame
        selection drops infer frames that lack ``model_cmd``, so a pure-warmup
        episode with no model output naturally yields zero usable frames.
    """
    file_list: dict[str, str] = episode_json.get("file_list") or {}

    if not file_list:
        total: int = episode_json.get("total") or len(episode_json.get("data", []))
        return [(0, total, "infer")]

    phases: list[tuple[int, int, str]] = []
    for key, value in file_list.items():
        # key format: "<idx>:<mode>"
        _idx_str, _, raw_mode = key.partition(":")
        start_str, end_str = value.split()
        start = int(start_str)
        end = int(end_str)
        if raw_mode not in {"infer", "takeover"}:
            raise ValueError(f"Unsupported RL phase mode {raw_mode!r} in key {key!r}")
        mode = raw_mode
        phases.append((start, end, mode))

    phases.sort(key=lambda t: t[0])
    return phases


def control_profile_from_phases(
    phases: list[tuple[int, int, str]], total: int
) -> str:
    """Derive the episode profile from a complete, non-overlapping phase list."""
    if total <= 0 or not phases:
        return "unknown"
    cursor = 0
    modes: set[str] = set()
    for start, end, mode in sorted(phases):
        if mode not in {"infer", "takeover"} or start != cursor or end <= start:
            return "unknown"
        cursor = end
        modes.add(mode)
    if cursor != total:
        return "unknown"
    if modes == {"takeover"}:
        return "teleop_only"
    if modes == {"infer"}:
        return "inference_only"
    if modes == {"infer", "takeover"}:
        return "mixed"
    return "unknown"


# ---------------------------------------------------------------------------
# Task 3: per-phase synthetic-master + valid-frame selection
# ---------------------------------------------------------------------------


def _ee_rotation_to_col6d(rot: Any) -> list[float]:
    """Robot EE orientation → 6D **column-convention** (first two columns of R).

    The robot records EE orientation in one of two raw forms:
      - quaternion ``[x, y, z, w]`` (4 floats) — the executed ``model_cmd.arm2_pose``
        tail (robot client encodes the served euler back to a quaternion to command);
      - ZYX euler ``[roll, pitch, yaw]`` (3 floats) — the ``follow_right_rotation`` /
        ``master_right_rotation`` keys written by the on-robot repack
        (``_p_pose_stamped``: quaternion→euler).

    The champion EE data config declares ``rotation_source_repr: rotation_6d_col``,
    so the ActionProcessor reads the raw ``*_ee_rotation_6D`` key as the first two
    COLUMNS of the rotation matrix and converts col→row itself. Emitting column-6D
    here makes that downstream col→row reproduce — bit-for-bit — the proprio the JAX
    EE serving fed the model: serving builds row-6D via ``euler_to_matrix_zyx_6d_nb``,
    whose euler→matrix is numerically identical to
    ``RotationConverter.euler_to_rotation_matrix`` (verified to ~1e-12), and the
    quaternion→euler convention matches the repack's ``_p_pose_stamped``. So both the
    obs (follow) and the cross-relative action (master − follow) stay train/serve
    consistent.
    """
    r = np.asarray(rot, dtype=np.float64)
    dim = r.shape[-1]
    if dim == 4:
        src = "quaternion"
    elif dim == 3:
        src = "euler"
    else:
        raise ValueError(
            f"EE rotation must be quaternion[4] or euler[3], got dim {dim}: {rot!r}"
        )
    return RotationConverter.convert(r[None, :], src, "rotation_6d_col")[0].tolist()


def _add_gripper_effort(syn: dict[str, Any], frame: dict[str, Any]) -> None:
    """Surface the right-gripper effort (DM-motor torque) for reward snap-to-release.

    repack folds the gripper effort into ``follow_right_joint_cur[6]`` (making it
    7-wide) once the recorder records the gripper ``joint_states``. Absent on legacy
    6-dim episodes; reward snap then falls back to the gripper position signal.
    """
    jc = frame.get("follow_right_joint_cur")
    if isinstance(jc, (list, tuple)) and len(jc) >= 7:
        syn["follow_right_gripper_effort"] = float(jc[6])


def _syn_frame_joint(frame: dict[str, Any], mode: str) -> Optional[dict[str, Any]]:
    """Joint-mode synthetic frame (the original behaviour). ``None`` = drop.

    Downstream the joint ActionProcessor expects ``master_right_joint_pos`` (6 arm
    joints + 1 gripper), ``master_right_gripper``, and the follow joint proprio.
    """
    if mode == "infer":
        mc = frame.get("model_cmd")
        if mc is None:
            return None  # gap frame — no usable action, drop
        arm2_joints: list[float] = list(mc["arm2_joints"])
        arm2_gripper: float = float(mc["arm2_gripper"])
        syn: dict[str, Any] = {
            "master_right_joint_pos": arm2_joints + [arm2_gripper],
            "master_right_gripper": arm2_gripper,
            "follow_right_joint_pos": frame["follow_right_joint_pos"],
            "follow_right_joint_cur": frame["follow_right_joint_cur"],
            "follow_right_gripper": frame["follow_right_gripper"],
        }
    else:  # takeover — keep the real master keys as-is
        syn = {
            "master_right_joint_pos": frame["master_right_joint_pos"],
            "master_right_gripper": frame["master_right_gripper"],
            "follow_right_joint_pos": frame["follow_right_joint_pos"],
            "follow_right_joint_cur": frame["follow_right_joint_cur"],
            "follow_right_gripper": frame["follow_right_gripper"],
        }
    _add_gripper_effort(syn, frame)
    return syn


def _syn_frame_ee(frame: dict[str, Any], mode: str) -> Optional[dict[str, Any]]:
    """EE-mode synthetic frame for a JAX pi05 EE base policy. ``None`` = drop.

    Downstream the EE ActionProcessor (champion ``*_master_ee6d_followrel`` config)
    expects, per the config's ``action_key_mapping`` raw keys:
    ``master_right_position`` (3), ``master_right_ee_rotation_6D`` (6, column-conv),
    ``master_right_gripper`` (1), ``follow_right_position`` (3),
    ``follow_right_ee_rotation_6D`` (6, column-conv), ``follow_right_gripper`` (1).

    EE inference episodes carry NO ``follow_right_gripper`` / ``master_right_gripper``
    keys; the follow gripper STATE is ``right_gripper_controller[0]`` and the executed
    master gripper command is ``model_cmd.arm2_gripper``. ``follow_right_gripper`` is
    still emitted (from the controller) so the reward snap-to-release detector reads
    the same key in both modes.
    """
    # follow (obs) — recorded follow EE pose + gripper STATE from the controller.
    follow = {
        "follow_right_position": frame["follow_right_position"],
        "follow_right_ee_rotation_6D": _ee_rotation_to_col6d(frame["follow_right_rotation"]),
        "follow_right_gripper": float(frame["right_gripper_controller"][0]),
    }
    if mode == "infer":
        mc = frame.get("model_cmd")
        if mc is None:
            return None  # gap frame — no usable action, drop
        pose = mc["arm2_pose"]  # position(3) + quaternion(4): executed master EE target
        master = {
            "master_right_position": [float(x) for x in pose[:3]],
            "master_right_ee_rotation_6D": _ee_rotation_to_col6d(pose[3:]),
            "master_right_gripper": float(mc["arm2_gripper"]),
        }
    else:  # takeover — human teleop drives the real master arm
        master = {
            "master_right_position": frame["master_right_position"],
            "master_right_ee_rotation_6D": _ee_rotation_to_col6d(frame["master_right_rotation"]),
            # ROS2 EE episodes carry no master_right_gripper; during takeover the
            # master gripper tracks the follow gripper command.
            "master_right_gripper": float(frame["right_gripper_controller"][0]),
        }
    syn = {**master, **follow}
    _add_gripper_effort(syn, frame)
    return syn


def build_synthetic_frames(
    data: list[dict[str, Any]],
    phases: list[tuple[int, int, str]],
    ee_mode: bool = False,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Build synthetic frames with normalised master-arm keys for RL training.

    Two interchangeable per-frame layouts, selected by ``ee_mode`` (decided by the
    base policy: joint policy → joint episodes, EE policy → EE episodes — see
    ``rl_data_source._processor_is_ee``):
    - ``ee_mode=False`` (default): joint keys (``master_right_joint_pos`` etc.) —
      see :func:`_syn_frame_joint`.
    - ``ee_mode=True``: EE keys (``master_right_position`` /
      ``master_right_ee_rotation_6D`` / ``follow_right_*``) — see
      :func:`_syn_frame_ee`. The rotation is emitted as column-convention 6D so the
      downstream ActionProcessor reproduces the served proprio exactly.

    Per-phase semantics (both modes):
    - ``"infer"`` frames source the executed master action from ``model_cmd``;
      frames **without** ``model_cmd`` are DROPPED (inference-delay gaps).
    - ``"takeover"`` frames keep the REAL master keys as-is; ALL frames kept.

    Frames whose global index falls outside every provided phase are dropped.

    Parameters
    ----------
    data:
        Raw per-frame dicts from the repacked episode JSON ``"data"`` list.
    phases:
        Phase list as returned by :func:`parse_phases` — sorted, non-overlapping,
        half-open intervals ``[start, end)`` with ``mode`` in
        ``{"infer", "takeover"}``.
    ee_mode:
        Select the EE per-frame layout instead of the joint one.

    Returns
    -------
    synthetic_frames:
        List of dicts with uniform keys (per the selected mode).  Same length as
        ``kept_global_indices``.
    kept_global_indices:
        Global ``data`` indices that were kept, in order.  Used by the caller
        for video frame decode and per-frame reward lookup.
    """
    build_one = _syn_frame_ee if ee_mode else _syn_frame_joint

    # Build a fast gi → mode lookup: sorted phases, iterate once.
    # For each global index we check phases in order (contiguous assumption).
    phase_iter = iter(phases)
    current_phase: tuple[int, int, str] | None = next(phase_iter, None)

    synthetic_frames: list[dict[str, Any]] = []
    kept_global_indices: list[int] = []

    for gi, frame in enumerate(data):
        # Advance phase cursor past phases that have ended.
        while current_phase is not None and gi >= current_phase[1]:
            current_phase = next(phase_iter, None)

        # Drop frames not covered by any phase.
        if current_phase is None or gi < current_phase[0]:
            continue

        _start, _end, mode = current_phase

        syn = build_one(frame, mode)
        if syn is None:
            continue  # gap frame — no usable action, drop

        synthetic_frames.append(syn)
        kept_global_indices.append(gi)

    return synthetic_frames, kept_global_indices


def find_true_end(episode_json: dict[str, Any]) -> int:
    """Return the index of the first rewarded frame, or ``len(data) - 1``.

    Searches ``episode_json["reward"]["human_given"]["rewards"]`` for the first
    entry ``v`` where ``v is not None`` and ``float(v) != 0.0``.  If no such
    entry exists (or the reward path is absent), returns ``len(data) - 1`` as
    a safe fallback.

    Parameters
    ----------
    episode_json:
        Full episode dict from a repacked ``.json`` file.

    Returns
    -------
    int
        Global frame index to use as the inclusive end of the usable episode.
        Downstream callers should slice ``data[:find_true_end(ep) + 1]``.
    """
    data_len: int = len(episode_json.get("data", []))
    fallback: int = max(0, data_len - 1)

    try:
        rewards: list[Any] = (
            episode_json["reward"]["human_given"]["rewards"]
        )
    except (KeyError, TypeError):
        return fallback

    for i, v in enumerate(rewards):
        if v is not None and float(v) != 0.0:
            return i

    return fallback
