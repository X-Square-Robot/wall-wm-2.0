"""vga_mot normalized action decoding.

Unnormalizes the engine's normalized actions, then -- for a checkpoint
trained on chunk-relative targets (``model_spec.action_target_space ==
"chunk_relative"``) -- reconstructs absolute pose by writing them under the
``_relative``-suffixed keys of
``harrix.common.robot_state_action.RobotStateActionData``'s compute-rule
graph and reading the plain (absolute) keys back -- the same
state-plus-delta mechanism pi05's ``delta_action`` already relies on. This
postprocessor never composes a rotation or adds a delta to a state itself;
that math lives once, family-agnostic, in ``robot_state_action.py``. For a
checkpoint trained on absolute targets (``"absolute"``, the manifest label
wall_x embeds) the unnormalized action already IS the pose: it is written
under the absolute keys and nothing is composed. Either way the engine's
echoed anchor is checked against the request's own observation (a batch/
session ordering bug shows up as a mismatch regardless of target space).
"""

from __future__ import annotations

import numpy as np
import torch

from harrix.common.robot import RobotAction
from harrix.model_executors.base import OutputPostprocessor
from harrix.model_executors.vga_mot.contract import VgaMotEngineOutput
from harrix.model_executors.vga_mot.conventions import (
    body_deltas_to_world,
    gripper_ratio_to_raw,
)
from harrix.model_executors.vga_mot.normalizer import (
    clamp_translation_reach,
    expand_translation,
    unscale_translation_steps,
)
from harrix.model_executors.vga_mot.spec import ACTION_DIM

#: Loose enough for float32 roundtrip through unnormalize/VAE-adjacent
#: pipelines, tight enough to catch a batch/session ordering bug (a wrong
#: sample's anchor is never merely a little off). The engine's anchor and
#: the request's own observation state are the same physical reading by
#: construction (see ``contract.VgaMotEngineOutput``), so any real gap here
#: is a bug, not sensor noise.
_ANCHOR_ATOL = 1e-3
_ANCHOR_RTOL = 1e-3

#: Position columns (both arms' xyz) within ``PREDICT_ACTION_KEYS``' 20D
#: layout (``left_pos[0:3], left_rot6d[3:9], left_grip[9], right_pos[10:13],
#: right_rot6d[13:19], right_grip[19]``).
DIAGNOSTIC_FIRST_STEP_POS_IDX = (0, 1, 2, 10, 11, 12)


def first_step_motion_mm(delta_first_step) -> float:
    """DIAGNOSTIC, independent of ground truth: the mean absolute magnitude
    (millimeters) of the model's own FIRST predicted step's end-effector
    position delta, across both arms.

    Open-loop pred-vs-GT error is blind to a train/serve semantic mismatch
    (chunk-relative deltas decoded as absolute, or a world-frame rotation
    applied on only one of the observation/action boundaries); this number
    is not: a physical arm cannot teleport in one control step, so a
    genuinely-relative first step lands at ~mm magnitude, and ~100mm means
    the decode semantics (or the world-frame rotation) are inverted. It
    rides the wire with every served chunk (see ``decode_batch``).

    The input is ALWAYS a first-step displacement from the anchor, whatever
    the checkpoint's target space: for a chunk-relative checkpoint the
    unnormalized first row itself, for an absolute one (``VgaMotModelSpec.
    action_target_space == "absolute"``) the unnormalized first pose minus
    the anchor -- ``decode_batch`` below forms it before calling here.
    ``delta_first_step``: ``[D]``, ``D == vga_mot.spec.ACTION_DIM`` (20),
    physical units, NOT the state-composed absolute pose
    ``RobotAction.left``/``.right`` carry.

    Raises rather than silently returning a number for the wrong shape: a
    caller reaching this with anything but the family's fixed 20D layout has
    a bug worth surfacing, not a value worth trusting.
    """

    delta_first_step = np.asarray(delta_first_step, dtype=np.float32).reshape(-1)
    if delta_first_step.shape[0] != ACTION_DIM:
        raise ValueError(
            "first_step_motion_mm expects vga_mot's fixed "
            f"{ACTION_DIM}D chunk-relative layout; got shape "
            f"{delta_first_step.shape}"
        )
    return float(
        np.abs(delta_first_step[list(DIAGNOSTIC_FIRST_STEP_POS_IDX)]).mean() * 1000.0
    )


class VgaMotOutputPostprocessor(OutputPostprocessor):
    def __init__(self, model_spec):
        self.model_spec = model_spec

    def decode_batch(self, outputs, action_contexts) -> list[RobotAction]:
        action_contexts = list(action_contexts)
        if not isinstance(outputs, VgaMotEngineOutput):
            raise TypeError(
                "vga_mot engine must return VgaMotEngineOutput; got "
                f"{type(outputs).__name__}"
            )

        normalized_actions = _as_tensor(outputs.normalized_actions, "normalized_actions")
        if normalized_actions.ndim != 3:
            raise ValueError(
                "vga_mot normalized actions must have shape [B,T,D], got "
                f"{tuple(normalized_actions.shape)}"
            )
        if len(normalized_actions) != len(action_contexts):
            raise ValueError(
                f"vga_mot action batch {len(normalized_actions)} != "
                f"contexts {len(action_contexts)}"
            )
        if normalized_actions.shape[-1] != self.model_spec.action_dim:
            raise ValueError(
                f"vga_mot action dim {normalized_actions.shape[-1]} != "
                f"{self.model_spec.action_dim}"
            )

        anchor = _as_tensor(outputs.anchor, "anchor")
        expected_anchor_shape = (len(action_contexts), self.model_spec.action_dim)
        if tuple(anchor.shape) != expected_anchor_shape:
            raise ValueError(
                f"vga_mot anchor must have shape {expected_anchor_shape}, got "
                f"{tuple(anchor.shape)}"
            )
        anchor = anchor.float().cpu()
        if self.model_spec.proprio_normalizer is not None:
            # The engine echoes back whatever proprio_condition it was given,
            # verbatim (preprocessing.py's own field docstring) -- when that
            # was z-scored (the policy has a proprio_encoder), undo it here
            # so the anchor round-trips through the same physical units the
            # request's own observation state is in, matching
            # _check_anchor's expectation below.
            anchor = self.model_spec.proprio_normalizer.unnormalize_data(anchor)
        # preprocessing mapped the raw gripper onto the [0, 1] ratio the
        # checkpoint trained on (spec.gripper_ratio); undo it so the anchor is
        # back in the request's raw units.
        anchor = gripper_ratio_to_raw(anchor, self.model_spec.gripper_ratio)

        decoded = self.model_spec.action_normalizer.unnormalize_data(
            normalized_actions.float().cpu()
        )
        if not torch.isfinite(decoded).all():
            raise FloatingPointError("vga_mot actions contain NaN or Inf")
        # The data side compressed the LENGTH of every translation delta
        # before z-scoring it, so that one shared metre-scale can cover a
        # 1 mm nudge and a 0.3 m reach; the model therefore predicts a
        # companded delta. Expand it back here, in metres, before anything
        # downstream treats it as a displacement. A no-op (identity) for a
        # checkpoint whose stats declare no companding.
        # (The max_delta_m clamp bounds the DISPLACEMENT, so under a per-step
        # scale it runs after the unscale below, not here.)
        step_scale = getattr(self.model_spec, "translation_step_scale", None) or {"type": "none"}
        step_scaled = step_scale.get("type", "none") != "none"
        decoded, clamped_steps = expand_translation(
            decoded,
            self.model_spec.translation_companding,
            max_delta_m=None if step_scaled else self.model_spec.max_delta_m,
        )
        if not torch.isfinite(decoded).all():
            # The inverse is a sinh: a normalized position the model should never
            # produce (|z| beyond ~25) overflows instead of merely being wrong.
            # Say so, rather than blaming the model's raw output, which was finite.
            raise FloatingPointError(
                "vga_mot actions overflowed the translation-companding inverse "
                f"({self.model_spec.translation_companding}); the model predicted a "
                "normalized position far outside anything it was trained on"
            )
        # The data side divided step k's translation delta by max(k + 1,
        # min_steps) before companding (a mean velocity in metres per step);
        # multiply it back, per step index within the chunk. Identity for a
        # checkpoint whose stats declare no step scale.
        if step_scaled:
            decoded = unscale_translation_steps(
                decoded, step_scale, self.model_spec.action_chunk_size
            )
            if self.model_spec.max_delta_m is not None:
                decoded, clamped_steps = clamp_translation_reach(
                    decoded, self.model_spec.max_delta_m
                )
        absolute = self.model_spec.action_target_space == "absolute"
        # Model space -> the raw-unit values harrix's compute rules consume:
        # gripper ratio -> raw in either space (the gripper is an absolute
        # opening under both), and body-frame deltas -> world frame using the
        # anchor pose (chunk_relative only -- an absolute pose has no delta
        # frame; the compute rules then compose state + delta, R_delta @ R_state).
        decoded = gripper_ratio_to_raw(decoded, self.model_spec.gripper_ratio).numpy()
        anchor = anchor.numpy()
        if not absolute and self.model_spec.frame == "body":
            decoded = np.stack([body_deltas_to_world(d, a) for d, a in zip(decoded, anchor)])

        results = []
        for action, sample_anchor, context in zip(decoded, anchor, action_contexts):
            self._check_anchor(context, sample_anchor)
            # chunk_relative: `action` is a delta, written under the
            # *_relative keys so the compute-rule graph composes it onto
            # the observed state. absolute: `action` is the pose, written
            # under the absolute keys directly (spec.predict_action_keys
            # already carries the right names for the checkpoint's space).
            context.save_action_data(
                action, predict_action_keys=list(self.model_spec.predict_action_keys)
            )
            # The diagnostic is always "how far the first step moves from
            # the anchor": the delta itself, or the pose minus the anchor.
            first_step = action[0] - sample_anchor if absolute else action[0]
            results.append(
                RobotAction(
                    control_mode="ee",
                    left=self._arm_action(context, "left"),
                    right=self._arm_action(context, "right"),
                    state_action=context,
                    model_action=action,
                    # Rides the wire automatically: RobotAdapter.encode_action
                    # merges .debug into the response dict (response.update
                    # (action.debug)), so a client reading the served chunk
                    # gets this diagnostic for free -- see module-level
                    # first_step_motion_mm's docstring for why it matters.
                    debug={
                        "diagnostic_first_step_motion_mm": first_step_motion_mm(
                            first_step
                        ),
                        # Non-zero means the companding inverse produced a
                        # distance beyond the recipe's own physical bound and
                        # was clamped: the model is predicting outside anything
                        # it trained on, and the chunk is not to be trusted.
                        # Batch-wide, not per sample -- it costs one number and
                        # a client that sees it at all should look at the log.
                        "diagnostic_companding_clamped_steps": clamped_steps,
                    },
                )
            )
        return results

    def _check_anchor(self, context, sample_anchor) -> None:
        observed = np.asarray(
            context.get_agent_pos(self.model_spec.obs_action_keys, strict=True),
            dtype=np.float32,
        ).reshape(-1)
        if not np.allclose(observed, sample_anchor, atol=_ANCHOR_ATOL, rtol=_ANCHOR_RTOL):
            raise ValueError(
                "vga_mot engine anchor does not match this request's own "
                "observation state -- a batch/session ordering bug, not a "
                "value to silently trust"
            )

    @staticmethod
    def _arm_action(context, side):
        position = context.data.get(f"action_{side}_ee_cartesian_pos")
        rotation = context.data.get(f"action_{side}_ee_rotation_6D")
        gripper = context.data.get(f"action_{side}_gripper")
        missing = [
            name
            for name, value in (
                ("position", position),
                ("rotation", rotation),
                ("gripper", gripper),
            )
            if value is None
        ]
        if missing:
            raise ValueError(f"vga_mot decoded no {side} arm " + "/".join(missing))
        action = np.concatenate(
            [np.asarray(part, dtype=np.float32) for part in (position, rotation, gripper)],
            axis=-1,
        )
        if not np.isfinite(action).all():
            raise FloatingPointError(f"vga_mot {side} arm action contains NaN or Inf")
        return action


def _as_tensor(value, name):
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"vga_mot engine must return a tensor or ndarray for {name!r}; got "
            f"{type(value).__name__}"
        )
    return value


__all__ = ["VgaMotOutputPostprocessor"]
