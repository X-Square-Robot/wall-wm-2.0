"""Convert arbitrary model action outputs to a shared absolute action space for fair L1 loss comparison.

Different VLA checkpoints emit actions in different representations:
- delta vs absolute
- 6D rotation (so3) vs RPY (Euler ZYX)

Absolute action space (dim=20):
    0..7   left arm   : xyz(3) + rpy(3) + gripper(1)
    7..14  right arm  : xyz(3) + rpy(3) + gripper(1)
    14..16 head       : pitch, yaw
    16..17 lift       : height
    17..20 car        : x, y, theta (or velocity_decomposed)

Delta action space (dim=26):
    0..10  left arm   : xyz(3) + rot(6) + gripper(1)
    10..20 right arm  : xyz(3) + rot(6) + gripper(1)
    20..22 head       : pitch, yaw
    22..23 lift       : height
    23..26 car        : x, y, theta (or velocity_decomposed)
"""

from __future__ import annotations

import dataclasses

import x2robot_utils.geometry as data_utils
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Raw model-output slice layout.
# Each entry maps a logical component to byte slices under two rotation modes:
#   "rpy" -> 3-dim Euler ZYX
#   "so3" -> 6-dim continuous rotation representation (Zhou et al. 2019)
_DOF_SLICE_CONFIG: Dict[str, Dict[str, Tuple[int, int]]] = {
    "left_xyz": {"rpy": (0, 3), "so3": (0, 3)},
    "left_rot": {"rpy": (3, 6), "so3": (3, 9)},
    "left_gripper": {"rpy": (6, 7), "so3": (9, 10)},
    "right_xyz": {"rpy": (7, 10), "so3": (10, 13)},
    "right_rot": {"rpy": (10, 13), "so3": (13, 19)},
    "right_gripper": {"rpy": (13, 14), "so3": (19, 20)},
    "head_actions": {"rpy": (14, 16), "so3": (20, 22)},
    "height": {"rpy": (16, 17), "so3": (22, 23)},
    "velocity_decomposed": {"rpy": (17, 20), "so3": (23, 26)},
    "car_pose": {"rpy": (17, 20), "so3": (23, 26)},
}

# Coarse layout: one entry per limb/component. Keys double as per-DOF
# L1 column names in the high-level summary.
ABS_LAYOUT_20: Dict[str, Tuple[int, int]] = {
    "left_arm": (0, 7),
    "right_arm": (7, 14),
    "head": (14, 16),
    "lift": (16, 17),
    "car": (17, 20),
}
ABS_LAYOUT_14: Dict[str, Tuple[int, int]] = {
    "left_arm": (0, 7),
    "right_arm": (7, 14),
}

# Fine layout: one entry per individual scalar dimension. Used alongside
# the coarse layout to surface per-axis L1 (e.g. left_roll vs left_pitch
# vs left_yaw) without losing the high-level rollup.
ABS_LAYOUT_20_FINE: Dict[str, Tuple[int, int]] = {
    "left_x": (0, 1),
    "left_y": (1, 2),
    "left_z": (2, 3),
    "left_roll": (3, 4),
    "left_pitch": (4, 5),
    "left_yaw": (5, 6),
    "left_gripper": (6, 7),
    "right_x": (7, 8),
    "right_y": (8, 9),
    "right_z": (9, 10),
    "right_roll": (10, 11),
    "right_pitch": (11, 12),
    "right_yaw": (12, 13),
    "right_gripper": (13, 14),
    "head_pitch": (14, 15),
    "head_yaw": (15, 16),
    "lift_height": (16, 17),
    "car_x": (17, 18),
    "car_y": (18, 19),
    "car_theta": (19, 20),
}
ABS_LAYOUT_14_FINE: Dict[str, Tuple[int, int]] = {
    k: v for k, v in ABS_LAYOUT_20_FINE.items() if v[1] <= 14
}


def get_abs_layout(abs_dim: int) -> Dict[str, Tuple[int, int]]:
    if abs_dim == 14:
        return ABS_LAYOUT_14
    if abs_dim == 20:
        return ABS_LAYOUT_20
    raise ValueError(f"abs_dim must be 14 or 20, got {abs_dim}")


def get_abs_layout_fine(abs_dim: int) -> Dict[str, Tuple[int, int]]:
    if abs_dim == 14:
        return ABS_LAYOUT_14_FINE
    if abs_dim == 20:
        return ABS_LAYOUT_20_FINE
    raise ValueError(f"abs_dim must be 14 or 20, got {abs_dim}")


# Absolute 6D rotation layout: per-arm rotation only (xyz / gripper are
# unchanged from decode_to_abs and not duplicated here). The 6D values are
# rotation-matrix entries and not comparable in scale to xyz, so we keep them
# in a separate metric namespace.
ABS_ROT6D_LAYOUT: Dict[str, Tuple[int, int]] = {
    "left_rot_6d": (0, 6),
    "right_rot_6d": (6, 12),
}


@dataclasses.dataclass
class ModelMeta:
    delta_action: bool
    action_rpy: bool
    state_rpy: bool
    model_action_dim: int
    available_model_action_dim: int
    model_type: str
    robot_type: Optional[str] = None
    abs_dim: int = 14
    # ``hand_layout`` is coarse ({"left_hand": (lo, hi), ...});
    # ``hand_layout_fine`` is per-joint ({"left_hand_j00": (lo, lo+1), ...}).
    hand_layout: Dict[str, Tuple[int, int]] = dataclasses.field(default_factory=dict)
    hand_layout_fine: Dict[str, Tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        abs_dim: int = 14,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "ModelMeta":
        """Build ModelMeta with three-tier precedence: override > inferred > default.

        Resolution order for each field:
          1. ``overrides[key]`` (manifest-provided, highest priority)
          2. ``_infer_meta_from_config(config)`` — derived from dof_config /
             agent_pos_config channel naming and dimensions
          3. ``config[key]`` or ``config["data"][key]`` (legacy explicit field)
          4. defensive default matching the v3.1_delta baseline

        ``overrides`` lets the user pin values from the eval manifest's
        """
        inferred = _infer_meta_from_config(config)
        overrides = overrides or {}

        def _pick(key: str, default):
            if key in overrides:
                return overrides[key]
            if inferred.get(key) is not None:
                return inferred[key]
            if key in config:
                return config[key]
            data = config.get("data", {}) or {}
            if key in data:
                return data[key]
            return default

        hand_layout, hand_layout_fine = _infer_hand_layout(
            config.get("dof_config") or {}
        )

        return cls(
            delta_action=bool(_pick("delta_action", True)),
            action_rpy=bool(_pick("action_rpy", False)),
            state_rpy=bool(_pick("state_rpy", True)),
            model_action_dim=int(_pick("model_action_dim", 20)),
            available_model_action_dim=int(_pick("available_model_action_dim", 32)),
            model_type=str(
                overrides.get("model_type") or config.get("model_type", "qwen2_5")
            ),
            robot_type=overrides.get("robot_type")
            or config.get("robot_type")
            or (config.get("data") or {}).get("robot_type"),
            abs_dim=abs_dim,
            hand_layout=hand_layout,
            hand_layout_fine=hand_layout_fine,
        )


def _infer_hand_layout(
    dof_config: Dict[str, int],
) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int]]]:
    """Locate dexterous-hand joint blocks within the raw action vector.

    The model emits actions in ``dof_config`` insertion order, so we
    walk the channels accumulating an offset and carve out any
    ``*hand_joint_pos`` channel. Returns ``(coarse, fine)`` where coarse
    maps ``left_hand``/``right_hand`` to their full slice and fine maps
    each joint (``left_hand_j00`` ...) to a width-1 slice. Both empty when
    no hand channel is present.
    """
    coarse: Dict[str, Tuple[int, int]] = {}
    fine: Dict[str, Tuple[int, int]] = {}
    offset = 0
    for key, dim in dof_config.items():
        dim = int(dim)
        if "hand_joint_pos" in key:
            if "left" in key:
                name = "left_hand"
            elif "right" in key:
                name = "right_hand"
            else:
                name = key
            coarse[name] = (offset, offset + dim)
            for j in range(dim):
                fine[f"{name}_j{j:02d}"] = (offset + j, offset + j + 1)
        offset += dim
    return coarse, fine


def _infer_meta_from_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Infer (delta_action, action_rpy, state_rpy, model_action_dim) from config.

    Reads ``dof_config`` and ``agent_pos_config`` channel names + dimensions:
      - ``_relative`` suffix on any arm xyz/rot channel  -> delta_action=True
      - rotation channel with dim==6                     -> 6D (action_rpy=False)
      - rotation channel with dim==3                     -> RPY (action_rpy=True)
      - state rotation channel with dim==6               -> state_rpy=False
      - model_action_dim                                 -> sum(dof_config.values())

    Returns a dict; values are None when the signal is absent or ambiguous,
    letting the caller fall back to explicit config or defaults.
    """
    dof_config = config.get("dof_config") or {}
    agent_pos_config = config.get("agent_pos_config") or {}

    delta_action = _infer_delta(dof_config)
    action_rpy = _infer_rotation_is_rpy(dof_config)
    state_rpy = _infer_rotation_is_rpy(agent_pos_config)
    model_action_dim = sum(int(v) for v in dof_config.values()) or None

    return {
        "delta_action": delta_action,
        "action_rpy": action_rpy,
        "state_rpy": state_rpy,
        "model_action_dim": model_action_dim,
    }


def _is_arm_pose_channel(key: str) -> bool:
    """Channels that carry per-step pose (xyz / rotation) — not gripper / pad."""
    if "gripper" in key or "padding" in key:
        return False
    return ("cartesian_pos" in key) or ("rotation" in key)


def _infer_delta(dof_dict: Dict[str, int]) -> Optional[bool]:
    arm_keys = [k for k in dof_dict if _is_arm_pose_channel(k)]
    if not arm_keys:
        return None
    return any(k.endswith("_relative") for k in arm_keys)


def _infer_rotation_is_rpy(dof_dict: Dict[str, int]) -> Optional[bool]:
    """Look at rotation-bearing channels: dim 6 -> 6D, dim 3 -> RPY, else unknown."""
    for key, dim in dof_dict.items():
        if "rotation" in key:
            d = int(dim)
            if d == 6:
                return False
            if d == 3:
                return True
    return None


def _grab(arr: np.ndarray, component: str, mode: str) -> Optional[np.ndarray]:
    """Return arr[:, lo:hi] for (component, mode) if it fits, else None."""
    lo, hi = _DOF_SLICE_CONFIG[component][mode]
    if hi > arr.shape[1]:
        return None
    return arr[:, lo:hi]


def decode_to_abs(
    action: np.ndarray,
    state: Optional[np.ndarray],
    meta: ModelMeta,
) -> np.ndarray:
    """Project a model's raw (T, model_action_dim) action to abs space.

    Args:
        action: (T, D_raw) raw model output.
        state:  (T, dof_state) unnormalized proprioception aligned with
                action's time axis; only the first frame's rotation slot is
                consumed (delta paths). Pass None if delta_action=False.
        meta:   model metadata describing the raw representation.

    Returns:
        (T, meta.abs_dim) array. Missing dimensions are np.nan.
    """
    if action.ndim != 2:
        raise ValueError(f"action must be (T, D); got shape {action.shape}")
    T = action.shape[0]
    out = np.full((T, meta.abs_dim), np.nan, dtype=np.float32)

    action_mode = "rpy" if meta.action_rpy else "so3"
    state_mode = "rpy" if meta.state_rpy else "so3"

    # ---- Left + right arm (always populated when present in raw) ----
    for side, abs_slot in (("left", (0, 7)), ("right", (7, 14))):
        xyz = _grab(action, f"{side}_xyz", action_mode)
        rot = _grab(action, f"{side}_rot", action_mode)
        grip = _grab(action, f"{side}_gripper", action_mode)
        if xyz is None or rot is None or grip is None:
            continue  # leave NaN for missing arm

        if meta.delta_action:
            if state is None:
                raise ValueError("state required when meta.delta_action=True")
            state_xyz = _grab(state, f"{side}_xyz", state_mode)
            state_rot = _grab(state, f"{side}_rot", state_mode)
            if state_xyz is None or state_rot is None:
                continue

            abs_xyz = xyz + state_xyz[0:1]
            abs_rpy = np.asarray(
                data_utils.compose_state_and_delta_to_abs_rpy(rot, state_rot[0])
            )
        else:
            abs_xyz = xyz
            abs_rpy = (
                rot
                if meta.action_rpy
                else np.asarray(data_utils.so3_to_euler_zyx_batch_nb(rot))
            )

        out[:, abs_slot[0] : abs_slot[0] + 3] = abs_xyz
        out[:, abs_slot[0] + 3 : abs_slot[0] + 6] = abs_rpy
        out[:, abs_slot[0] + 6 : abs_slot[0] + 7] = grip

    # ---- Head / lift / car (only for abs_dim=20) ----
    if meta.abs_dim == 20:
        # These slots are scalar / velocity by convention; pass through raw
        # values if the model emits them, otherwise leave NaN.
        head = _grab(action, "head_actions", action_mode)
        if head is not None:
            out[:, 14:16] = head[:, :2]

        height = _grab(action, "height", action_mode)
        if height is not None:
            out[:, 16:17] = height[:, :1]

        car = _grab(action, "car_pose", action_mode)
        if car is not None:
            out[:, 17:20] = car[:, :3]

    return out


def abs_dim_validity(dof_mask: np.ndarray, meta: ModelMeta) -> np.ndarray:
    """Project the raw per-DOF ``dof_mask`` onto the abs space.

    Returns a ``(meta.abs_dim,)`` bool array: ``True`` where the abs dim is
    backed by valid (non-padded) raw model dims, using the SAME
    ``_DOF_SLICE_CONFIG`` mapping ``decode_to_abs`` reads. Lets the caller
    NaN-out abs dims whose source is padding — e.g. the gripper slot for a
    dexterous hand (no gripper) or a missing arm — so they are excluded from L1
    instead of being scored against the ``NaN->0`` filled ground truth.

    Args:
        dof_mask: ``(T, D_raw)`` per-frame validity (1=valid, 0=padded) from the
                  dataset epilogue (``~isnan(action)``).
        meta:     model metadata (rotation mode + abs_dim).

    A component is valid only if all of its raw source dims are valid in every
    frame. Components absent from the raw output stay ``False`` (NaN in L1).
    """
    if dof_mask.ndim != 2:
        raise ValueError(f"dof_mask must be (T, D); got shape {dof_mask.shape}")
    mode = "rpy" if meta.action_rpy else "so3"
    valid = np.zeros(meta.abs_dim, dtype=bool)

    def _ok(component: str) -> bool:
        g = _grab(dof_mask, component, mode)
        return g is not None and bool(np.all(g != 0))

    for side, base in (("left", 0), ("right", 7)):
        valid[base : base + 3] = _ok(f"{side}_xyz")
        valid[base + 3 : base + 6] = _ok(f"{side}_rot")
        valid[base + 6] = _ok(f"{side}_gripper")
    if meta.abs_dim == 20:
        valid[14:16] = _ok("head_actions")
        valid[16] = _ok("height")
        valid[17:20] = _ok("car_pose")
    return valid


def decode_abs_rot6d(
    action: np.ndarray,
    state: Optional[np.ndarray],
    meta: ModelMeta,
) -> np.ndarray:
    """Return (T, 12) absolute rotation in 6D form for [left, right] arms.

    The 6D representation (first two rows of the rotation matrix, flattened)
    is continuous in SO(3), unlike Euler ZYX which jumps at ±π. We compute
    it separately from decode_to_abs() so that 6D L1 — not comparable in
    scale to xyz — lives in its own metric namespace.

    Missing arms (or missing state for delta paths) are filled with NaN.
    """
    if action.ndim != 2:
        raise ValueError(f"action must be (T, D); got shape {action.shape}")
    T = action.shape[0]
    out = np.full((T, 12), np.nan, dtype=np.float32)

    action_mode = "rpy" if meta.action_rpy else "so3"
    state_mode = "rpy" if meta.state_rpy else "so3"

    for side, slot in (("left", (0, 6)), ("right", (6, 12))):
        rot = _grab(action, f"{side}_rot", action_mode)
        if rot is None:
            continue

        if meta.delta_action:
            if state is None:
                raise ValueError("state required when meta.delta_action=True")
            state_rot = _grab(state, f"{side}_rot", state_mode)
            if state_rot is None:
                continue

            if meta.action_rpy:
                # Delta rotation in RPY: compose to abs RPY first, then to 6D.
                abs_rpy = np.asarray(
                    data_utils.compose_state_and_delta_to_abs_rpy(rot, state_rot[0])
                )
                abs6 = np.asarray(data_utils.euler_to_matrix_zyx_6d_nb(abs_rpy))
            else:
                # Delta rotation in 6D SO(3): need state in 6D form too.
                if meta.state_rpy:
                    state_rot_6d = np.asarray(
                        data_utils.euler_to_matrix_zyx_6d_nb(state_rot[0:1])
                    )[0]
                else:
                    state_rot_6d = state_rot[0]
                abs6 = np.asarray(
                    data_utils.compose_state_and_delta_to_abs_6d(rot, state_rot_6d)
                )
        else:
            if meta.action_rpy:
                abs6 = np.asarray(data_utils.euler_to_matrix_zyx_6d_nb(rot))
            else:
                abs6 = rot  # already 6D

        out[:, slot[0] : slot[1]] = abs6

    return out
