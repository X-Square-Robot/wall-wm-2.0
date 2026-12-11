"""Within-chunk, GT-relative motion regularization on the predicted clean action.

The initial pose is the chunk anchor (p=0, R=I). No edge crosses a chunk
boundary, so independent min-over-K chunk selection remains valid. This is
deliberately opt-in and restricted to the shared EE20 velstep4 data contract.
"""
import math
import torch
import torch.nn.functional as F


def validate_continuity(config):
    if config is None:
        return
    allowed = {'contract', 'position_weight', 'rotation_weight', 'max_sigma',
               'start_step', 'warmup_steps'}
    if set(config) - allowed or config.get('contract') not in ('ee20_velstep4', 'ee20_linear200'):
        raise ValueError('continuity requires an explicit ee20_velstep4 or ee20_linear200 contract')
    for key in ('position_weight', 'rotation_weight'):
        if not math.isfinite(float(config[key])) or float(config[key]) < 0:
            raise ValueError(f'Invalid continuity {key}')
    if not 0 < float(config['max_sigma']) <= 1:
        raise ValueError('continuity max_sigma must be in (0, 1]')
    for key in ('start_step', 'warmup_steps'):
        if int(config[key]) < 0 or int(config[key]) != config[key]:
            raise ValueError(f'Invalid continuity {key}')


def ramp(config, step):
    return min(1., max(0., (step - config['start_step']) / max(1, config['warmup_steps'])))


def rotation_matrix(x):
    """Same two-row Gram-Schmidt convention as dataset RotationConverter."""
    a = F.normalize(x[..., :3], dim=-1, eps=1e-6)
    b = x[..., 3:]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1, eps=1e-6)
    return torch.stack((a, b, torch.linalg.cross(a, b)), dim=-2)


def decode_position(x, chunk_size, contract='ee20_velstep4'):
    """Undo 4mm z-score, radial asinh(1.5mm), then max(k+1,4).

    Cap the inverse at the dataset's 1m outlier bound to keep bad early x0
    estimates numerically bounded. The primary flow loss remains unclipped.
    """
    if contract == 'ee20_linear200':
        return x.float() * .2
    if contract != 'ee20_velstep4':
        raise ValueError(f'Unknown position contract: {contract}')
    y = x.float() * .004
    r = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    steps = torch.arange(1, chunk_size + 1, device=x.device).clamp_min(4).float()[:, None]
    q = r / .0015
    max_q = torch.asinh(1. / (.0015 * steps))
    # sinh(q)/q tends to 1 at zero; both branches must have finite derivatives.
    ratio = torch.sinh(torch.minimum(q, max_q)) / q.clamp_min(1e-6)
    ratio = torch.where(q < 1e-6, torch.ones_like(ratio), ratio)
    return y * ratio * steps


def continuity_per_chunk(pred_x0, target, sigma, is_pad, dof_mask, chunk_size, config):
    """Return weighted [B,C] objective, valid-step counts and component scores.

    Translation compares adjacent displacements (scale 1cm). Rotation compares
    world-frame SO(3) increments using squared chordal distance (0.1rad scale),
    which avoids acos's singular derivative at zero. Legitimate GT motion costs
    zero; this does not encourage the model to stand still.
    """
    b, t, d = target.shape
    if d != 20 or t % chunk_size:
        raise ValueError('continuity requires EE20 and a whole number of chunks')
    shape = (b, t // chunk_size, chunk_size)
    valid = torch.ones((b, t), device=target.device, dtype=torch.bool)
    if is_pad is not None:
        valid &= ~is_pad.bool()
    counts = valid.reshape(shape).sum(-1).float()
    sig = sigma.float()
    if sig.ndim == 0:
        sig = sig.expand(b, t)
    elif sig.ndim == 1:
        sig = sig[:, None].expand(b, t)
    valid &= sig <= float(config['max_sigma'])
    masks = torch.ones_like(target, dtype=torch.bool) if dof_mask is None else dof_mask.bool()
    masks = masks & valid[..., None]
    # Invalid dimensions cannot leak through NaNs or the inverse companding.
    pred = torch.where(masks, pred_x0.float(), 0.).reshape(*shape, d)
    truth = torch.where(masks, target.float(), 0.).reshape(*shape, d)
    masks = masks.reshape(*shape, d)
    position = torch.zeros_like(counts)
    rotation = torch.zeros_like(counts)
    identity6 = pred.new_tensor([1, 0, 0, 0, 1, 0])
    for offset in (0, 10):
        pm = masks[..., offset:offset+3].all(-1)
        rm = masks[..., offset+3:offset+9].all(-1)
        # Anchor is valid if the first target is valid; no edge spans a masked gap.
        pm = pm & torch.cat((pm[..., :1], pm[..., :-1]), -1)
        rm = rm & torch.cat((rm[..., :1], rm[..., :-1]), -1)
        positions = [decode_position(a[..., offset:offset+3], chunk_size, config['contract']) for a in (pred, truth)]
        velocities = [torch.diff(p, dim=-2, prepend=torch.zeros_like(p[..., :1, :])) for p in positions]
        pe = F.smooth_l1_loss(velocities[0] / .01, velocities[1] / .01, reduction='none').mean(-1)
        increments = []
        for a in (pred, truth):
            r = rotation_matrix(a[..., offset+3:offset+9] * .25 + identity6)
            anchor = torch.eye(3, device=r.device, dtype=r.dtype).expand(*r.shape[:-3], 1, 3, 3)
            prev = torch.cat((anchor, r[..., :-1, :, :]), -3)
            increments.append(r @ prev.transpose(-1, -2))
        re = (increments[0] - increments[1]).square().sum((-1, -2)) / (2 * .1**2)
        position = position + (pe * pm).sum(-1) / counts.clamp_min(1) / 2
        rotation = rotation + (re * rm).sum(-1) / counts.clamp_min(1) / 2
    total = float(config['position_weight']) * position + float(config['rotation_weight']) * rotation
    return total, counts, {'continuity_position': position, 'continuity_rotation': rotation}


def reduce_chunks(values, counts):
    return (values * counts).sum(-1) / counts.sum(-1).clamp_min(1)
