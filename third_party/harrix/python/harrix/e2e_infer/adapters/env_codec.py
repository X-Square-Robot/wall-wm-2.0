"""Env payload <-> canonical robot contract codecs, shared by every family.

Each environment codec turns observations into a ``RobotExecutorRequest``.
Proprioception uses named fields in ``RobotStateActionData``. The codec reads
the action chunk from the decoded ``state_action`` when the environment
expects absolute poses.

A field a rig cannot observe is reported as absent (zero value *and* zero
mask, at the checkpoint's width) rather than as an observed zero, which is a
different statement to the model - see ``_EnvRobotStateActionData``.

This module is pure NumPy plus the shared robot contracts, so the mapping can
be unit tested without a checkpoint or a GPU.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from harrix.common.robot import RobotAction, RobotExecutorRequest, RobotObservation
from harrix.common.robot_state_action import RobotStateActionData
# _DOF_MASK_ZERO_KEYS is the single source for "DOF groups the single-arm
# LIBERO rig has no sensor/actuator for". It drives both the action mask and
# the set of proprio fields that are allowed to be absent, so it is imported
# rather than restated here.
from harrix.e2e_infer.envs.libero.codec import _DOF_MASK_ZERO_KEYS, decode_chunk
from x2robot_utils.geometry import euler_to_matrix_zyx_6d_nb


# LIBERO's env payload names the wrist camera "wrist_view"; the model's camera
# vocabulary calls the same physical camera "right_wrist_view".
_LIBERO_VIEW_SOURCES = {"face_view": "face_view", "right_wrist_view": "wrist_view"}

# Match the joint groups masked out by RobotwinEnv._get_dof_mask.
_ROBOTWIN_UNCONTROLLED_DOF_KEYS = frozenset(
    ("head_actions", "height", "velocity_decomposed")
)


def _bare(key: str) -> str:
    """Strip the teleop role prefix from a dof/agent_pos config key."""
    return key.replace("follow_", "").replace("master_", "")


@dataclasses.dataclass
class _EnvRobotStateActionData(RobotStateActionData):
    """Canonical container that sizes *absent* proprio slots from the checkpoint.

    ``RobotStateActionData`` encodes "the rig did not observe this field" as an
    unset slot, and then sizes that slot from the module-global ``dof_dims``
    table. ``dof_dims`` is a table constant, not the checkpoint contract: a
    two-finger-gripper checkpoint declares ``follow_left_gripper: 2`` while
    ``dof_dims["left_gripper"]`` is 1, so the unset slot comes back one column
    short and the proprio vector no longer matches ``agent_pos_config``. There
    is also no way to say "absent, and this wide" through the base container:
    saving an explicit zero row makes ``get_agent_pos_mask`` report the field as
    observed, which is a different (and wrong) statement to the model.

    So the env codecs declare their absent fields here, and both the value and
    the mask block for those fields come from ``agent_pos_config``.
    """

    absent_fields: frozenset = frozenset()

    def __post_init__(self):
        super().__post_init__()
        unknown = sorted(set(self.absent_fields) - set(self.agent_pos_config))
        if unknown:
            raise ValueError(
                f"absent proprio fields {unknown} are not part of "
                f"agent_pos_config {dict(self.agent_pos_config)}"
            )

    def get_agent_pos(self, obs_action_keys=None, *, strict=False):
        blocks = []
        for key in self._resolve_keys(obs_action_keys):
            if key in self.absent_fields:
                blocks.append(self._absent_block(key))
            else:
                blocks.append(super().get_agent_pos([key], strict=strict))
        return np.concatenate(blocks, axis=2)

    def get_agent_pos_mask(self, obs_action_keys=None):
        blocks = []
        for key in self._resolve_keys(obs_action_keys):
            if key in self.absent_fields:
                blocks.append(self._absent_block(key))
            else:
                blocks.append(super().get_agent_pos_mask([key]))
        return np.concatenate(blocks, axis=2)

    def _resolve_keys(self, obs_action_keys):
        if obs_action_keys is None:
            return list(self.agent_pos_config)
        return list(obs_action_keys)

    def _absent_block(self, key: str) -> np.ndarray:
        # (1, 1, dim) so it concatenates with the base container's blocks.
        return np.zeros((1, 1, int(self.agent_pos_config[key])))


def _require_vector(observation: dict, key: str, dim: int, env: str) -> np.ndarray:
    if key not in observation:
        raise KeyError(f"{env} payload is missing observation field {key!r}")
    value = np.asarray(observation[key], dtype=np.float32).reshape(-1)
    if value.shape[0] != dim:
        raise ValueError(
            f"{env} observation field {key!r} must hold {dim} values; "
            f"got shape {np.shape(observation[key])}"
        )
    return value


def _select_views(observation: dict, cam_names, sources, env: str) -> dict:
    """Pick the model's cameras out of the payload, failing on a missing one."""
    views = {}
    for cam_name in cam_names:
        payload_key = sources.get(cam_name, cam_name)
        image = observation.get(payload_key)
        if image is None:
            raise KeyError(
                f"{env} payload has no image for camera {cam_name!r} "
                f"(payload key {payload_key!r}); available: "
                f"{sorted(k for k, v in observation.items() if np.ndim(v) == 3)}"
            )
        views[cam_name] = np.asarray(image)
    return views


def _new_state(task, absent_fields) -> RobotStateActionData:
    """Build the empty canonical container for one request.

    ``absent_fields`` names the ``agent_pos_config`` entries this rig cannot
    observe; they are reported to the model as zero value + zero mask, sized
    from the checkpoint's own ``agent_pos_config``.
    """
    return _EnvRobotStateActionData(
        dof_config=dict(task.dof_config),
        agent_pos_config=dict(task.agent_pos_config),
        # The decoder writes the predicted chunk back under these keys.
        predict_action_keys=list(task.dof_config.keys()),
        absent_fields=frozenset(absent_fields),
    )


def _save_state_field(
    state: RobotStateActionData, key: str, value: np.ndarray, dim: int
) -> None:
    """Store one (1, dim) proprio field, failing loud on an unknown key.

    ``RobotStateActionData.save_state_data_with_key`` only warns for unknown
    keys and shape mismatches, which later surfaces as a silently zero-filled
    proprio slot. Check first so the field name reaches the caller.
    """
    bare = _bare(key)
    if f"state_{bare}" not in state.data:
        raise ValueError(
            f"proprio field {key!r} has no canonical state slot "
            f"(state_{bare} is not part of RobotStateActionData)"
        )
    state.save_state_data_with_key(value.reshape(1, dim), key, gt_dim=dim)


def _validate_agent_pos_width(state: RobotStateActionData, env: str) -> None:
    expected = sum(int(dim) for dim in state.agent_pos_config.values())
    width = int(np.asarray(state.agent_pos).shape[-1])
    if width != expected:
        raise ValueError(
            f"{env} proprio width {width} != agent_pos_config width {expected}; "
            f"agent_pos_config={dict(state.agent_pos_config)}"
        )


def _dof_mask(task, action_horizon: int, masked_keys) -> np.ndarray:
    total_dof = sum(int(dim) for dim in task.dof_config.values())
    dof_mask = np.ones((1, int(action_horizon), total_dof))
    start = 0
    for key, dim in task.dof_config.items():
        dim = int(dim)
        if key in masked_keys:
            dof_mask[:, :, start : start + dim] = 0
        start += dim
    return dof_mask


# ============================================================
# LIBERO (single right arm, delta end-effector action space)
# ============================================================


def _libero_state_values(observation: dict) -> dict:
    """Canonical right-arm state fields derivable from a LIBERO payload."""
    eef_pos = _require_vector(observation, "eef_pos", 3, "LIBERO")
    eef_axisangle = _require_vector(observation, "eef_axisangle", 3, "LIBERO")
    gripper = _require_vector(observation, "gripper", 1, "LIBERO")

    rotation = eef_axisangle.reshape(1, 3)
    # The 6D rotation is computed here rather than left to the container's
    # compute rule: ComputedDict swallows compute failures and returns None,
    # which get_agent_pos would turn into a silently zero-filled slot. Same
    # call and dtype path as envs/libero/codec.py::encode_proprio.
    rotation_6d = (
        euler_to_matrix_zyx_6d_nb(rotation.astype(np.float64))
        .reshape(1, 6)
        .astype(np.float32)
    )
    return {
        "right_ee_cartesian_pos": eef_pos.reshape(1, 3),
        "right_ee_rotation": rotation,
        "right_ee_rotation_6D": rotation_6d,
        "right_gripper": gripper.reshape(1, 1),
    }


def libero_request(
    observation: dict,
    instruction: str,
    *,
    task,
    action_horizon: int,
    cam_names,
) -> RobotExecutorRequest:
    """Convert one LIBERO payload into a canonical executor request.

    ``observation`` is the bundle ``envs/libero/codec.py::encode_raw_obs`` emits
    (``eef_pos``, ``eef_axisangle``, ``gripper``, ``face_view``,
    ``wrist_view``). ``task`` is the typed training ``TaskConfig``: it owns the
    dof/agent_pos contract, and this codec never invents a field it declares.
    """
    state_values = _libero_state_values(observation)

    # key -> observed value, or None for a field the rig cannot observe.
    resolved: dict[str, np.ndarray | None] = {}
    for key, dim in task.agent_pos_config.items():
        dim = int(dim)
        bare = _bare(key)
        value = state_values.get(bare)
        if value is None:
            if key in _DOF_MASK_ZERO_KEYS:
                # The single-arm LIBERO rig genuinely has no such sensor. It is
                # declared absent (zero value, zero mask, checkpoint width) -
                # this is the trained contract, not a silent zero fill.
                resolved[key] = None
                continue
            raise ValueError(
                f"LIBERO payload cannot provide proprio field {key!r} required "
                f"by agent_pos_config; the checkpoint expects a robot state "
                "this env does not observe"
            )
        if bare == "right_gripper" and value.shape[1] < dim:
            # The env emits one gripper qpos but some checkpoints train with
            # both finger dims, which mirror each other (qpos[1] ~= -qpos[0]);
            # mirror-pad instead of feeding an out-of-distribution zero.
            pad = np.repeat(-value[:, :1], dim - value.shape[1], axis=1)
            value = np.concatenate([value, pad], axis=1).astype(np.float32)
        if value.shape[1] != dim:
            raise ValueError(
                f"agent_pos_config[{key!r}]={dim} does not match the LIBERO "
                f"observation dimension {value.shape[1]}"
            )
        resolved[key] = value

    state = _new_state(
        task, [key for key, value in resolved.items() if value is None]
    )
    for key, value in resolved.items():
        if value is not None:
            _save_state_field(state, key, value, int(task.agent_pos_config[key]))

    _validate_agent_pos_width(state, "LIBERO")
    state.dof_mask = _dof_mask(task, action_horizon, _DOF_MASK_ZERO_KEYS)

    return RobotExecutorRequest(
        observation=RobotObservation(
            state=state,
            views=_select_views(
                observation, cam_names, _LIBERO_VIEW_SOURCES, "LIBERO"
            ),
        ),
        instruction=instruction,
    )


def libero_chunk(action: RobotAction, *, task) -> np.ndarray:
    """Extract the 7-dof ``[pos3, rot3, grip1]`` chunk the LIBERO env steps.

    LIBERO's controller consumes end-effector *deltas*, which is exactly what
    the model emits, so the raw model chunk is sliced by the training dof
    layout - the absolute reconstruction in ``state_action`` is not used here.
    """
    if action.model_action is None:
        raise ValueError(
            "LIBERO chunk decode requires RobotAction.model_action (the raw "
            "delta action chunk); the executor returned none"
        )
    return np.asarray(
        decode_chunk(np.asarray(action.model_action, dtype=np.float32), task),
        dtype=np.float32,
    )


# ============================================================
# RoboTwin (dual arm, absolute end-effector / joint action space)
# ============================================================


def robotwin_request(
    observation: dict,
    instruction: str,
    *,
    task,
    action_horizon: int,
    cam_names,
) -> RobotExecutorRequest:
    """Convert one RoboTwin payload into a canonical executor request.

    ``RobotwinEnv._encode_model_obs`` already builds a ``RobotStateActionData``
    and hands its ``agent_pos`` row over as ``proprio``, so this codec is a
    pass-through of that canonical vector: it is split back into the same named
    fields, in ``agent_pos_config`` order, that produced it.

    The flattened vector alone cannot say which fields the rig actually set -
    the container zero-fills the ones it did not (head / height / velocity, and
    the joint or ee half the control mode does not use). The env therefore
    hands its ``agent_pos_mask`` over as ``proprio_mask`` and this codec
    reproduces it instead of declaring everything observed; "observed exactly
    0" is a different statement to the model than "absent".
    """
    if "proprio" not in observation:
        raise KeyError("RoboTwin payload is missing observation field 'proprio'")
    if "proprio_mask" not in observation:
        raise KeyError(
            "RoboTwin payload is missing observation field 'proprio_mask'; "
            "the env must hand over the agent_pos_mask that goes with proprio "
            "(RobotwinEnv._encode_model_obs), otherwise fields the rig never "
            "set would be sent to the model as observed zeros"
        )
    proprio = np.asarray(observation["proprio"], dtype=np.float32).reshape(-1)
    proprio_mask = np.asarray(observation["proprio_mask"], dtype=np.float32).reshape(-1)

    expected = sum(int(dim) for dim in task.agent_pos_config.values())
    for name, value in (("proprio", proprio), ("proprio_mask", proprio_mask)):
        if value.shape[0] != expected:
            raise ValueError(
                f"RoboTwin {name} width {value.shape[0]} != agent_pos_config "
                f"width {expected}; agent_pos_config={dict(task.agent_pos_config)}"
            )

    # key -> observed slice, or None for a field the env reported as absent.
    resolved: dict[str, np.ndarray | None] = {}
    offset = 0
    for key, dim in task.agent_pos_config.items():
        dim = int(dim)
        mask_slice = proprio_mask[offset : offset + dim]
        if np.all(mask_slice == 1.0):
            resolved[key] = proprio[offset : offset + dim]
        elif np.all(mask_slice == 0.0):
            resolved[key] = None
        else:
            raise ValueError(
                f"RoboTwin proprio_mask is partially set for field {key!r} "
                f"({mask_slice.tolist()}); a proprio field is either observed "
                "or absent as a whole"
            )
        offset += dim

    state = _new_state(
        task, [key for key, value in resolved.items() if value is None]
    )
    for key, value in resolved.items():
        if value is not None:
            _save_state_field(state, key, value, int(task.agent_pos_config[key]))

    _validate_agent_pos_width(state, "RoboTwin")
    state.dof_mask = _dof_mask(task, action_horizon, _ROBOTWIN_UNCONTROLLED_DOF_KEYS)

    return RobotExecutorRequest(
        observation=RobotObservation(
            state=state,
            views=_select_views(observation, cam_names, {}, "RoboTwin"),
        ),
        instruction=instruction,
    )


def robotwin_chunk(action: RobotAction, *, task) -> np.ndarray:
    """Rebuild the absolute chunk ``RobotwinEnv.execute_chunk`` consumes.

    The env re-splits the returned array by ``dof_config`` and serializes it as
    absolute end-effector (or joint) commands, so the values are read back from
    the decoded ``state_action`` - the same absolute fields the serving-side
    action serializer reads. Which of the two the container holds is decided by
    ``model.delta_action``: a delta checkpoint writes the prediction into the
    ``_relative`` slots and the container composes ``state + delta``, while an
    absolute checkpoint writes the absolute fields directly. Set it wrong and
    this returns ``state + absolute_pose`` without raising.
    """
    state = action.state_action
    if state is None:
        raise ValueError(
            "RoboTwin chunk decode requires RobotAction.state_action; the "
            "executor returned none"
        )
    widths = []
    columns: list[np.ndarray | None] = []
    for key, dim in task.dof_config.items():
        dim = int(dim)
        widths.append(dim)
        if key == "action_padding":
            # Virtual width-padding slot: no actuator behind it, so there is no
            # action field to resolve. Same rule as the agent_pos loop - the env
            # re-splits the chunk by dof_config and skips this block, so it only
            # has to keep the following columns at their trained offsets.
            columns.append(None)
            continue
        bare = _bare(key)
        value = state.data.get(f"action_{bare}")
        if value is None:
            raise ValueError(
                f"RoboTwin chunk decode cannot resolve absolute action field "
                f"'action_{bare}' for dof key {key!r}; the state needed to "
                "compose it is missing from the observation"
            )
        value = np.asarray(value, dtype=np.float32)
        if value.ndim == 1:
            value = value[None]
        if value.shape[1] != dim:
            raise ValueError(
                f"action field 'action_{bare}' has width {value.shape[1]}, "
                f"dof_config[{key!r}]={dim}"
            )
        columns.append(value)

    horizons = {column.shape[0] for column in columns if column is not None}
    if not horizons:
        raise ValueError(
            "RoboTwin chunk decode found no actuated dof group in dof_config "
            f"{dict(task.dof_config)}; only virtual padding slots"
        )
    if len(horizons) != 1:
        raise ValueError(
            f"RoboTwin action fields disagree on the chunk length: {sorted(horizons)}"
        )
    horizon = horizons.pop()
    return np.concatenate(
        [
            np.zeros((horizon, width), dtype=np.float32)
            if column is None
            else column
            for column, width in zip(columns, widths)
        ],
        axis=1,
    )


__all__ = [
    "libero_chunk",
    "libero_request",
    "robotwin_chunk",
    "robotwin_request",
]
