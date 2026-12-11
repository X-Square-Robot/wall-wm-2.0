"""Physical adjacent-step checks, before velstep scaling or normalization.

Accepts absolute poses or poses relative to ONE fixed reference, never per-chunk
re-anchored poses. Missing DOFs/padding do not create artificial transitions.
"""
import math
import numpy as np

from .chunk_relative_action import SLOT_POS_DELTA, SLOT_ROT6D_DELTA
from .rotation import RotationConverter


def resolve_action_jump(config):
    if config is None:
        return None
    keys = {'max_position_step_m', 'max_rotation_step_deg'}
    if set(config) != keys:
        raise ValueError(f'action_jump requires exactly {sorted(keys)}')
    result = {k: float(v) for k, v in config.items()}
    if any(not math.isfinite(v) or v <= 0 for v in result.values()):
        raise ValueError('action_jump thresholds must be finite and positive')
    if result['max_rotation_step_deg'] > 180:
        raise ValueError('action_jump rotation threshold must be <= 180 degrees')
    return result


def check_action_jumps(values, valid, layout, config, *, label):
    if config is None:
        return
    values, valid = np.asarray(values), np.asarray(valid, dtype=bool)
    if values.ndim != 2 or values.shape != valid.shape:
        raise ValueError('action_jump expects matching [T,D] values and validity')
    for slot in layout.slots:
        if slot.kind not in (SLOT_POS_DELTA, SLOT_ROT6D_DELTA):
            continue  # Gripper switches are legitimate discrete events.
        x = values[:, slot.slice]
        present = valid[:, slot.slice].all(axis=-1)
        if not np.isfinite(x[present]).all():
            raise ValueError(f'action jump: nonfinite {label} {slot.key}')
        pairs = np.flatnonzero(present[1:] & present[:-1])
        if not len(pairs):
            continue
        a, b = x[pairs], x[pairs+1]
        if slot.kind == SLOT_POS_DELTA:
            distance = np.linalg.norm(b-a, axis=-1)
            limit, unit = config['max_position_step_m'], 'm'
        else:
            for block in (a, b):
                rows = block.reshape(-1, 2, 3)
                if (np.linalg.norm(np.cross(rows[:, 0], rows[:, 1]), axis=-1) < 1e-8).any():
                    raise ValueError(f'action jump: degenerate rotation {label} {slot.key}')
            ra = RotationConverter.rotation_6d_to_matrix(a)
            rb = RotationConverter.rotation_6d_to_matrix(b)
            cosine = (np.sum(ra * rb, axis=(-2, -1))-1)/2
            distance = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            limit, unit = config['max_rotation_step_deg'], 'deg'
        bad = np.flatnonzero(distance > limit)
        if len(bad):
            j = int(bad[0])
            raise ValueError(f'action jump: {label} {slot.key} step {pairs[j]}->{pairs[j]+1}: '
                             f'{distance[j]:.6g}{unit} > {limit:g}{unit}')
